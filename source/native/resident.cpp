#include "llama.h"
#include "ggml-cpu.h"
#include "nlohmann/json.hpp"
#include <jni.h>
#include <unistd.h>
#include <sys/resource.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>
#include <string>
#ifdef __ANDROID__
#include <android/trace.h>
#endif
using J=nlohmann::json;
using Clock=std::chrono::steady_clock;
using Stamp=Clock::time_point;
static double dt(Stamp t,Stamp e=Clock::now()){return std::chrono::duration<double,std::milli>(e-t).count();}
static std::atomic<int> graphs{0},mats{0};
// All graph invocations are serialized by the engine. Workers observe their own
// slot once per graph. This checks participation, not CPU placement or busy time.
static std::atomic<unsigned> mask{0}, entries{0}, wrong{0};
static int configured=8;
struct Team { int plan; unsigned mask,entries,wrong; };
static std::array<Team,4> teams{};
extern "C" void p28_observe_worker(int slot,int width) {
    if(width!=configured || slot<0 || slot>=width || slot>=8) wrong.fetch_add(1,std::memory_order_relaxed);
    else mask.fetch_or(1u<<slot,std::memory_order_relaxed);
    entries.fetch_add(1,std::memory_order_relaxed);
}
static std::atomic<bool> stopping{false};
extern "C" enum ggml_status __real_ggml_graph_compute(ggml_cgraph*,ggml_cplan*);
extern "C" enum ggml_status __wrap_ggml_graph_compute(ggml_cgraph *g,ggml_cplan *p){
    int idx=graphs++;mask=entries=wrong=0;
    unsigned mm=0;
    for(int i=0;i<ggml_graph_n_nodes(g);++i) {
        const auto *n=ggml_graph_node(g,i);
        if((n->flags&GGML_TENSOR_FLAG_COMPUTE)&&(n->op==GGML_OP_MUL_MAT||n->op==GGML_OP_MUL_MAT_ID))++mm;
    }
    mats+=mm;
    const int planned=p->n_threads;
    auto status=__real_ggml_graph_compute(g,p);
    if(idx>=0 && idx<int(teams.size()))teams[idx]={planned,mask.load(),entries.load(),wrong.load()};
    return status;
}

static void trace_begin(const char *s){
#ifdef __ANDROID__
    ATrace_beginSection(s);
#endif
}
static void trace_end(){
#ifdef __ANDROID__
    ATrace_endSection();
#endif
}
namespace {
struct Sample{const char *id,*q;};
#include "fixture.h"
static_assert(std::size(tests)==100 && std::size(head)==6150);
void check(bool ok,const char *why){if(!ok)throw std::runtime_error(why);}
std::vector<llama_token> tokenize(const llama_vocab* v,const std::string& s){
    int n=llama_tokenize(v,s.data(),s.size(),nullptr,0,false,true);
    check(n<0 && n>=-512,"input_length");
    std::vector<llama_token> x(-n);
    check(llama_tokenize(v,s.data(),s.size(),x.data(),x.size(),false,true)==-n,"tokenize");
    return x;
}
bool abortCheck(void*){return stopping.load(std::memory_order_relaxed);}
struct Section{
    explicit Section(const char *name){trace_begin(name);}
    ~Section(){trace_end();}
};
struct Watch {
    rusage before{};
    bool ok;
    Stamp start;
    Watch(){
        graphs=0;mats=0;
        ok=getrusage(RUSAGE_SELF,&before)==0;start=Clock::now();
    }
    void finish(J& r,Stamp end){
        rusage after{};
        bool valid=ok&&getrusage(RUSAGE_SELF,&after)==0;
        auto us=[](timeval t){return int64_t(t.tv_sec)*1000000+t.tv_usec;};
        r["ms"]=dt(start,end);
        r["cpu_graph"]=graphs.load();r["cpu_mat"]=mats.load();
        r["threads"]=configured;
        r["teams"]=J::array();
        check(graphs.load()<=int(teams.size()),"graph_count");
        for(int i=0;i<graphs.load();++i){
            const auto &t=teams[i];
            check(t.plan==configured && !t.wrong && t.entries==unsigned(configured)
                && t.mask==((1u<<configured)-1),"worker_mismatch");
            r["teams"].push_back({t.plan,t.entries,t.mask});
        }
        r["rusage_ok"]=valid;
        if(valid){
            r["minor_faults"]=after.ru_minflt-before.ru_minflt;
            r["major_faults"]=after.ru_majflt-before.ru_majflt;
            r["voluntary_cs"]=after.ru_nvcsw-before.ru_nvcsw;
            r["involuntary_cs"]=after.ru_nivcsw-before.ru_nivcsw;
            r["peak_kib"]=after.ru_maxrss;
            r["user_us"]=us(after.ru_utime)-us(before.ru_utime);
            r["system_us"]=us(after.ru_stime)-us(before.ru_stime);
        }
    }
};
struct Engine {
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model{nullptr,llama_model_free};
    std::unique_ptr<llama_context,decltype(&llama_free)> ctx{nullptr,llama_free};
    llama_memory_t mem=nullptr;
    const llama_vocab* vocab=nullptr;
    const std::string base=std::string("<|im_start|>user\n")+promptTemplate+"\n句子";
    const int ids[5]={49607,83446,124896,21365,5144};
    int ub=32,sequence=0,generation=0;
    std::vector<llama_token> prefix;
    bool ready=false;
    J open(const std::string &path,int limit){
        Section step("P29.load");Watch w;
        check(limit==32,"limit");ub=limit;configured=8;
        static std::once_flag init;
        std::call_once(init,[]{llama_backend_init();});
        auto mp=llama_model_default_params();mp.use_mmap=true;mp.n_gpu_layers=0;
        mp.progress_callback=[](float,void*){return !stopping.load();};
        {Section part("P29.weights");model.reset(llama_model_load_from_file(path.c_str(),mp));}
        check(bool(model),"model_load");vocab=llama_model_get_vocab(model.get());
        check(llama_vocab_n_tokens(vocab)==130560&&llama_model_n_layer(model.get())==24&&
             llama_model_n_params(model.get())==1080632832LL&&llama_vocab_bos(vocab)==0,"wrong_model");
        auto loaded=Clock::now();
        auto cp=llama_context_default_params();
        cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;cp.offload_kqv=false;cp.op_offload=false;
        cp.n_ctx=512;cp.n_batch=512;cp.n_ubatch=ub;cp.n_threads=8;cp.n_threads_batch=8;
        cp.abort_callback=abortCheck;cp.abort_callback_data=nullptr;
        {Section part("P29.context");ctx.reset(llama_init_from_model(model.get(),cp));}
        check(ctx&&llama_n_ctx(ctx.get())==512&&llama_n_ubatch(ctx.get())==(unsigned)ub,"context");
        int k=0;
        for(auto term:{"库存","预约","打卡","拒绝","其他"})
            check(tokenize(vocab,term)==std::vector<llama_token>{ids[k++]},"mapping");
        prefix=tokenize(vocab,base);prefix.insert(prefix.begin(),0);
        mem=llama_get_memory(ctx.get());check(mem&&prefix.size()==67,"prefix");
        auto done=Clock::now();J r;w.finish(r,done);
        r.update(J{{"kind","load"},{"engine","e2e29"},{"pid",getpid()},{"threads",8},{"ubatch",ub},
            {"ctx",512},{"prefix",67},{"weight_ms",dt(w.start,loaded)},{"context_ms",dt(loaded,done)},
            {"plan",planHash},{"head",headHash},{"rules",rulesHash},{"backend","cpu"}});
        return r;
    }
    J select(int n){
        check(ctx && (n==8),"thread_value");
        llama_synchronize(ctx.get());
        ready=false;
        llama_set_n_threads(ctx.get(),n,n);
        configured=n;
        int dec=llama_n_threads(ctx.get()), bat=llama_n_threads_batch(ctx.get());
        check(n==dec && n==bat,"threads_not_set");
        return J{{"decode",dec},{"batch",bat}};
    }
    bool atPrefix(){return llama_memory_seq_pos_min(mem,0)==0&&llama_memory_seq_pos_max(mem,0)==66;}
    J warm(){
        check(ctx!=nullptr,"state");ready=false;
        Section part("P29.prefix_67");Watch w;
        llama_memory_clear(mem,false);check(llama_memory_seq_pos_max(mem,0)==-1,"clear");
        check(!llama_decode(ctx.get(),llama_batch_get_one(prefix.data(),67)),"decode_prefix");
        llama_synchronize(ctx.get());check(atPrefix(),"boundary");ready=true; ++generation;
        J r;w.finish(r,Clock::now());r["kind"]="prefix";r["tokens"]=67;
        return r;
    }
    J ask(const std::string &q){
        check(ready&&atPrefix(),"state");
        check(!q.empty()&&q.size()<=400&&q.find('\0')==std::string::npos&&q.find("<|")==std::string::npos,"input_invalid");
        Section req("P29.request");Watch w;
        std::vector<llama_token> x;
        {Section stage("P29.tokenize");
            x=tokenize(vocab,base+"："+q+"\n类别：<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
            x.insert(x.begin(),0);
        }
        int n=x.size();check(n>67&&n<512&&std::equal(prefix.begin(),prefix.end(),x.begin()),"input_boundary");
        auto t1=Clock::now();
        {Section stage("P29.forward");check(!llama_decode(ctx.get(),llama_batch_get_one(x.data()+67,n-67)),"decode");}
        auto t2=Clock::now();
        llama_synchronize(ctx.get());
        const float *z=llama_get_logits_ith(ctx.get(),-1);
        check(z&&llama_memory_seq_pos_max(mem,0)==n-1,"logits");
        auto t3=Clock::now();
        trace_begin("P29.linear");
        std::array<int,1020> f{};std::array<float,1025> features{};
        std::array<double,5> z5{};
        for(int k=0;k<1020;k++){
            double v=z[64+128*k];check(std::isfinite(v)&&std::abs(v)<100000,"nonfinite_feature");
            f[k]=int(std::lround(v*1000.));features[k]=float(f[k]/1000.);
        }
        for(int k=0;k<5;k++){
            double v=z[ids[k]];check(std::isfinite(v)&&std::abs(v)<100000,"nonfinite_logit");
            z5[k]=std::nearbyint(v*10000.0)/10000.0;features[1020+k]=float(z5[k]*4.0);
        }
        std::array<float,5> scores{};
        for(int k=0;k<5;k++){
            for(int j=0;j<1025;j++)scores[k]+=head[(k+1)*1025+j]*(features[j]-head[j]);
            check(std::isfinite(scores[k]),"nonfinite_score");
        }
        int linear=std::max_element(scores.begin(),scores.end())-scores.begin();
        trace_end();auto t4=Clock::now();
        {Section stage("P29.trim");check(llama_memory_seq_rm(mem,0,67,-1)&&atPrefix(),"trim");}
        auto done=Clock::now();J r;w.finish(r,done);
        check(graphs.load()==(n-67+ub-1)/ub&&mats.load()>0,"graph");
        r.update(J{{"kind","result"},{"seq",++sequence},{"tokens",n},{"reused",67},{"evaluated",n-67},{"remaining",67},
            {"token_ms",dt(w.start,t1)},{"forward_ms",dt(t1,t2)},{"sync_ms",dt(t2,t3)},{"head_ms",dt(t3,t4)},
            {"trim_ms",dt(t4,done)},{"linear",linear},{"x",f},{"z",z5},{"score",scores}});
        return r;
    }
};
// All ownership changes and calls are serialized. Cancellation only flips an atomic.
std::mutex serial;
std::unique_ptr<Engine> live;
}
extern "C" JNIEXPORT void JNICALL Java_org_minilab_e2e29_Engine_cancel(JNIEnv*,jclass){
    stopping.store(true);
}
extern "C" JNIEXPORT jstring JNICALL Java_org_minilab_e2e29_Engine_invoke(JNIEnv*env,jclass,jint op,jint limit,jbyteArray bytes){
    std::lock_guard<std::mutex> guard(serial);
    try{
        jsize n=bytes?env->GetArrayLength(bytes):0;
        check(n<=8192,"input_length");std::string value(n,0);
        if(n)env->GetByteArrayRegion(bytes,0,n,reinterpret_cast<jbyte*>(value.data()));
        if(env->ExceptionCheck())return nullptr;
        J out;
        if(op==0){
            live.reset();stopping=false;out={{"kind","released"}};
        }else{
            check(!stopping,"cancelled");
            if(op==1){
                check(!live,"already_open");
                live=std::make_unique<Engine>();out=live->open(value,limit);
            }else{
                check(live!=nullptr,"closed");
                if(op==2){
                    const std::string r=live->select(limit).dump();
                    return env->NewStringUTF(r.c_str());
                }
                check(op==3 && (limit==0||limit==1),"opcode");
                Section segment(limit?"P29.8.build":"P29.8.hit");
                auto started=Clock::now();
                J prefix=nullptr;
                if(limit)prefix=live->warm();
                check(!stopping,"cancelled");
                J answer=live->ask(value);
                double wall=dt(started);
                out=J{{"generation",live->generation},{"prefix",std::move(prefix)},
                      {"answer",std::move(answer)},{"native_wall_ms",wall}};
            }
            check(!stopping,"cancelled");
        }
        return env->NewStringUTF(out.dump(-1,' ',true).c_str());
    }catch(const std::exception& err){
        std::string reason=stopping?"cancelled":err.what();
        if(reason.rfind("input_",0)!=0)live.reset();
        if(reason.size()>64||reason.find_first_not_of("abcdefghijklmnopqrstuvwxyz_")!=std::string::npos)reason="engine_error";
        return env->NewStringUTF(("{\"error\":\""+reason+"\"}").c_str());
    }catch(...){live.reset();return env->NewStringUTF("{\"error\":\"native_error\"}");}
}
