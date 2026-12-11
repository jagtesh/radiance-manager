#include <hip/hip_runtime.h>
#include <rad_abi.h>
#include <rad_plugin.h>
#include "zaya_sf.h"

namespace {
using namespace zaya_math;
using namespace zaya_sf;

template<class T> T* ptr(const RadArgs* args, int index) {
    const auto* tensor = rad_arg_in(args, index);
    return tensor ? static_cast<T*>(tensor->data) : nullptr;
}
int dim(const RadArgs* args, int index, int axis = 0) {
    return int(rad_arg_in(args, index)->shape[axis]);
}
int launch_status() { return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE; }

__global__ void stage_canvas(const int32_t* ids, const int32_t* positions, const int32_t* cu,
                             int rows, int decode, int32_t* all_ids, int32_t* all_pos,
                             int32_t* anchors, int32_t* bases) {
    const int seq = blockIdx.x, lane = threadIdx.x;
    const int begin = cu[seq], end = cu[seq+1];
    const int anchor = seq < decode ? begin : end - 1;
    const int p = positions[anchor];
    if (lane == 0) {
        anchors[seq] = anchor;
        bases[seq] = p;
    }
    for (int i = begin + lane; i < end; i += blockDim.x) {
        all_ids[i] = ids[i];
        all_pos[i] = positions[i];
    }
    if (lane < Canvas) {
        all_ids[rows + seq * Canvas + lane] = Mask;
        all_pos[rows + seq * Canvas + lane] = p + lane + 1;
    }
}

__device__ Bf history_at(const Bf* channel, int p) {
    return p < 0 ? Bf(0) : channel[p % Window];
}

__device__ Bf projected(const Bf* q, const Bf* k, const Bf* vd, int row, int channel) {
    if (channel < Q) return q[size_t(row)*Q+channel];
    if (channel < C) return k[size_t(row)*K+channel-Q];
    return vd[size_t(row)*HalfV+channel-C];
}

__global__ void causal_and_canvas_cca(
    const Bf* q, const Bf* k, const Bf* vc, const Bf* vd, const Bf* dw, const Bf* db,
    const Bf* gw, const Bf* gb, const Bf* temp, const Bf* state, const int32_t* cu,
    const int32_t* slots, const int32_t* pos, const int32_t* anchors, int seqs, int real_rows,
    Bf* oq, Bf* ok, Bf* ov) {
    const int row=blockIdx.x, head=blockIdx.y, d=threadIdx.x;
    const bool is_mask=row>=real_rows;
    int seq=0;
    if (is_mask) {
        seq=(row-real_rows)/Canvas;
    } else {
        while (seq+1<seqs && row>=cu[seq+1]) ++seq;
    }
    const int begin=cu[seq], slot=slots[seq];
    if (slot<0) return;
    const int channel=head*H+d;
    const Bf* past=state+(size_t(slot)*History+channel)*Window;
    int last=row-1, older=row-2;
    if (is_mask) {
        const int canvas_offset=(row-real_rows)%Canvas;
        if (canvas_offset==0) { last=anchors[seq]; older=last-1; }
        if (canvas_offset==1) older=anchors[seq];
    }
    const Bf prev=last>=begin?projected(q,k,vd,last,channel):history_at(past,pos[begin]+last-begin);
    const Bf prev2=older>=begin?projected(q,k,vd,older,channel):history_at(past,pos[begin]+older-begin);
    const Bf cur=projected(q,k,vd,row,channel);
    if (head==QH+KH) {
        ov[size_t(row)*K+d]=vc[size_t(row)*HalfV+d];
        ov[size_t(row)*K+HalfV+d]=prev;
        return;
    }

    __shared__ Bf before[H], now[H];
    __shared__ float square[H];
    before[d]=depthwise(prev2,prev,dw+2*channel,db[channel]);
    now[d]=depthwise(prev,cur,dw+2*channel,db[channel]);
    __syncthreads();
    const Bf* weight=gw+size_t(channel)*H*2;
    float x=load(gb[channel]);
    for (int j=0;j<H;++j) {
        x=fmaf(load(before[j]),load(weight[2*j]),x);
        x=fmaf(load(now[j]),load(weight[2*j+1]),x);
    }
    const Bf* qr=q+size_t(row)*Q;
    const Bf* kr=k+size_t(row)*K;
    const float skip=head<QH?q_residual(qr,kr,head,d):k_residual(qr,kr,head-QH,d);
    x=bf(bf(x)+skip);
    square[d]=x*x;
    __syncthreads();
    for (int stride=H/2;stride;stride/=2) {
        if (d<stride) square[d]+=square[d+stride];
        __syncthreads();
    }
    const float scale=bf(sqrtf(float(H))/fmaxf(bf(sqrtf(square[0])),.0078125f));
    const float norm=bf(x*scale);
    if(head<QH) oq[size_t(row)*Q+channel]=store(norm);
    else ok[size_t(row)*K+channel-Q]=store(norm*load(temp[head-QH]));
}

/* Delay the write until every row has read the previous step's state. The last
 * nine projected causal tokens cover every possible accept count. */
__global__ void commit_cca_history(const Bf* q,const Bf* k,const Bf* vd,Bf* state,
                                   const int32_t* cu,const int32_t* slots,const int32_t* pos) {
    const int seq=blockIdx.x, channel=blockIdx.y*blockDim.x+threadIdx.x;
    const int slot=slots[seq];
    if(slot<0 || channel>=History) return;
    const int begin=cu[seq],end=cu[seq+1], first=pos[begin];
    Bf* past=state+(size_t(slot)*History+channel)*Window;
    for(int r=max(begin,end-Window);r<end;++r)
        past[(first+r-begin)%Window]=projected(q,k,vd,r,channel);
}

/* A wave shares each loaded K/V vector among four mask queries. Split the prefix
 * across workgroups so a long context supplies independent work on every WGP. */
__global__ void canvas_attention(const Bf* q, const Bf* k, const Bf* v, const Bf* kv,
                                 const int32_t* table, int table_pitch, int block_size,
                                 int64_t bp, int64_t hp, int64_t pp, const int32_t* base,
                                 int real_rows, int slots, int tiles, float* partial, Bf* out) {
    constexpr int Waves = 8, Queries = 4;
    const int seq=blockIdx.x/(Canvas/Queries), first_mask=(blockIdx.x%(Canvas/Queries))*Queries;
    const int head=blockIdx.y, tile=blockIdx.z;
    const int tid=threadIdx.x, lane=tid%32, wave=tid/32;
    const int kh=head/(QH/KH), prefix=base[seq]+1;
    const int canvas_from=real_rows+seq*Canvas;
    float acc[Queries][4]={}, x[Queries][4], high[Queries], denom[Queries]={};
    #pragma unroll
    for(int m=0;m<Queries;++m) {
        high[m]=-INFINITY;
        const Bf* query=q+size_t(canvas_from+first_mask+m)*Q+head*H;
        for(int j=0;j<4;++j) x[m][j]=load(query[lane+32*j]);
    }
    const int first=tile*AttentionTile, end=min(first+AttentionTile,prefix+Canvas);
    for(int t=first+wave;t<end;t+=Waves) {
        const Bf *key,*val;
        if(t<prefix) {
            const int page=table[size_t(seq)*table_pitch+t/block_size];
            if(page<0) continue;
            key=kv+size_t(page)*bp+kh*hp+(t%block_size)*pp;
            val=key+H;
        } else {
            key=k+size_t(canvas_from+t-prefix)*K+kh*H;
            val=v+size_t(canvas_from+t-prefix)*K+kh*H;
        }
        float keyvec[4],valuevec[4];
        for(int j=0;j<4;++j) {
            keyvec[j]=load(key[lane+32*j]);
            valuevec[j]=load(val[lane+32*j]);
        }
        #pragma unroll
        for(int m=0;m<Queries;++m) {
            float score=0;
            for(int j=0;j<4;++j) score=fmaf(x[m][j],keyvec[j],score);
            for(int d=16;d;d/=2) score+=__shfl_down(score,d,32);
            score=__shfl(score,0,32)*0.08838834764831845f;
            const float new_high=fmaxf(high[m],score);
            const float a=expf(high[m]-new_high), b=expf(score-new_high);
            denom[m]=denom[m]*a+b;
            for(int j=0;j<4;++j) acc[m][j]=acc[m][j]*a+b*valuevec[j];
            high[m]=new_high;
        }
    }
    __shared__ float highs[Queries][Waves], denoms[Queries][Waves], sums[Queries][Waves][H];
    #pragma unroll
    for(int m=0;m<Queries;++m) {
        if(lane==0) { highs[m][wave]=high[m]; denoms[m][wave]=denom[m]; }
        for(int j=0;j<4;++j) sums[m][wave][lane+32*j]=acc[m][j];
    }
    __syncthreads();
    if(tid>=H) return;
    #pragma unroll
    for(int m=0;m<Queries;++m) {
        float peak=-INFINITY, numerator=0, divisor=0;
        for(int w=0;w<Waves;++w) peak=fmaxf(peak,highs[m][w]);
        for(int w=0;w<Waves;++w) {
            if(!denoms[m][w]) continue;
            const float weight=expf(highs[m][w]-peak);
            numerator+=sums[m][w][tid]*weight;
            divisor+=denoms[m][w]*weight;
        }
        const int mask=first_mask+m;
        if(tiles==1) {
            out[size_t(canvas_from+mask)*Q+head*H+tid]=store(numerator/divisor);
        } else {
            float* dst=partial+(((size_t(tile)*slots+seq)*Canvas+mask)*QH+head)*(H+2);
            dst[tid]=numerator;
            if(tid==0) { dst[H]=peak; dst[H+1]=divisor; }
        }
    }
}

__global__ void merge_canvas_attention(const float* partial,int real_rows,int slots,int tiles,Bf* out) {
    const int seq=blockIdx.x,head=blockIdx.y,mask=blockIdx.z,d=threadIdx.x;
    const float* first=partial+((size_t(seq)*Canvas+mask)*QH+head)*(H+2);
    const size_t stride=size_t(slots)*Canvas*QH*(H+2);
    float peak=-INFINITY;
    for(int tile=0;tile<tiles;++tile) peak=fmaxf(peak,first[tile*stride+H]);
    float num=0,denom=0;
    for(int tile=0;tile<tiles;++tile) {
        const float* it=first+tile*stride;
        if(!it[H+1]) continue;
        const float weight=expf(it[H]-peak);
        num+=weight*it[d];
        denom+=weight*it[H+1];
    }
    out[(size_t(real_rows)+seq*Canvas+mask)*Q+head*H+d]=store(num/denom);
}

__global__ void save_canvas(const Bf* hidden, const int32_t* ids, const int32_t* base,
                            int rows, int width, int slots, Bf* saved, int32_t* bases) {
    const int seq=blockIdx.x, mask=blockIdx.y, id=ids[seq];
    if (id<0 || id>=slots) return;
    if (!mask && !threadIdx.x) bases[id]=base[seq];
    const size_t from=(size_t(rows)+seq*Canvas+mask)*width;
    const size_t to=(size_t(id)*Canvas+mask)*width;
    for (int i=threadIdx.x;i<width;i+=blockDim.x) saved[to+i]=hidden[from+i];
}

__global__ void gather_canvas(const Bf* saved, const int32_t* bases, const int32_t* ids,
                              const int32_t* cu, const int32_t* positions, int slots, int width,
                              Bf* selected) {
    const int seq=blockIdx.x, proposal=blockIdx.y, id=ids[seq];
    const int offset=id>=0 && id<slots ? positions[cu[seq]]-bases[id] : -1;
    const bool valid=offset>=1 && offset+Drafts<=Canvas;
    const size_t from=valid ? (size_t(id)*Canvas+offset+proposal)*width : 0;
    const size_t to=(size_t(seq)*Drafts+proposal)*width;
    for (int i=threadIdx.x;i<width;i+=blockDim.x) selected[to+i]=valid?saved[from+i]:Bf(0);
}
}

extern "C" int zaya_sf_stage(const RadArgs* a, RadStream stream) {
    hipLaunchKernelGGL(stage_canvas,dim3(dim(a,2)-1),dim3(128),0,(hipStream_t)stream,
        ptr<int32_t>(a,0),ptr<int32_t>(a,1),ptr<int32_t>(a,2),dim(a,0),dim(a,3)-1,
        ptr<int32_t>(a,4),ptr<int32_t>(a,5),ptr<int32_t>(a,6),ptr<int32_t>(a,7));
    return launch_status();
}
extern "C" int zaya_sf_cca(const RadArgs* a, RadStream stream) {
    const auto* state=rad_arg_in(a,9);
    if (!state || state->rank!=3 || state->shape[1]!=History || state->shape[2]!=Window) return RAD_E_SHAPE;
    const auto* anchors=ptr<int32_t>(a,13);
    const int n=dim(a,11), rows=dim(a,0);
    hipLaunchKernelGGL(causal_and_canvas_cca,dim3(rows,QH+KH+1),dim3(H),0,(hipStream_t)stream,
        ptr<Bf>(a,0),ptr<Bf>(a,1),ptr<Bf>(a,2),ptr<Bf>(a,3),ptr<Bf>(a,4),ptr<Bf>(a,5),
        ptr<Bf>(a,6),ptr<Bf>(a,7),ptr<Bf>(a,8),ptr<Bf>(a,9),
        ptr<int32_t>(a,10),ptr<int32_t>(a,11),ptr<int32_t>(a,12),anchors,
        n, rows-(anchors?n*Canvas:0),ptr<Bf>(a,14),ptr<Bf>(a,15),ptr<Bf>(a,16));
    if(const int status=launch_status();status<0) return status;
    hipLaunchKernelGGL(commit_cca_history,dim3(n,(History+127)/128),dim3(128),0,(hipStream_t)stream,
        ptr<Bf>(a,0),ptr<Bf>(a,1),ptr<Bf>(a,3),ptr<Bf>(a,9),
        ptr<int32_t>(a,10),ptr<int32_t>(a,11),ptr<int32_t>(a,12));
    return launch_status();
}
extern "C" int zaya_sf_attention(const RadArgs* a, RadStream stream) {
    const auto* kv=rad_arg_in(a,3);
    const auto* table=rad_arg_in(a,4);
    const int n=dim(a,5), tiles=dim(a,6), slots=dim(a,6,1), real_rows=dim(a,0)-n*Canvas;
    if (!kv || kv->rank!=4 || kv->stride[3]!=1 || kv->shape[3]!=2*H) return RAD_E_SHAPE;
    hipLaunchKernelGGL(canvas_attention,dim3(n*(Canvas/4),QH,tiles),dim3(256),0,(hipStream_t)stream,
        ptr<Bf>(a,0),ptr<Bf>(a,1),ptr<Bf>(a,2),ptr<Bf>(a,3),ptr<int32_t>(a,4),
        int(table->stride[0]),int(kv->shape[2]),kv->stride[0],kv->stride[1],kv->stride[2],
        ptr<int32_t>(a,5),real_rows,slots,tiles,ptr<float>(a,6),ptr<Bf>(a,7));
    if(const int status=launch_status();status<0) return status;
    if(tiles>1)
        hipLaunchKernelGGL(merge_canvas_attention,dim3(n,QH,Canvas),dim3(H),0,(hipStream_t)stream,
            ptr<float>(a,6),real_rows,slots,tiles,ptr<Bf>(a,7));
    return launch_status();
}
extern "C" int zaya_sf_save(const RadArgs* a, RadStream stream) {
    const int n=dim(a,1);
    hipLaunchKernelGGL(save_canvas,dim3(n,Canvas),dim3(256),0,(hipStream_t)stream,
        ptr<Bf>(a,0),ptr<int32_t>(a,1),ptr<int32_t>(a,2),dim(a,0)-n*Canvas,
        dim(a,0,1),dim(a,4),ptr<Bf>(a,3),ptr<int32_t>(a,4));
    return launch_status();
}
extern "C" int zaya_sf_gather(const RadArgs* a, RadStream stream) {
    hipLaunchKernelGGL(gather_canvas,dim3(dim(a,2),Drafts),dim3(256),0,(hipStream_t)stream,
        ptr<Bf>(a,0),ptr<int32_t>(a,1),ptr<int32_t>(a,2),ptr<int32_t>(a,3),ptr<int32_t>(a,4),
        dim(a,1),dim(a,5,1),ptr<Bf>(a,5));
    return launch_status();
}
