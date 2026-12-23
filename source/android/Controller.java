package org.minilab.e2e29;
import android.app.*;
import android.content.*;
import android.net.Uri;
import android.os.*;
import android.util.AtomicFile;
import org.json.*;
import java.io.*;
import java.security.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.concurrent.*;

final class Controller {
    static final int IDLE=0,FILE=1,RUN=2,SAVE=3;
    private static Controller instance;
    static synchronized Controller get(Context c){
        if(instance==null)instance=new Controller(c.getApplicationContext());
        return instance;
    }
    final Context app;
    final Handler main=new Handler(Looper.getMainLooper());
    final ExecutorService worker=Executors.newSingleThreadExecutor();
    final File model;
    final AtomicFile cache;
    final PowerManager power;
    final ActivityManager mem;
    volatile JSONArray plan;
    volatile boolean stopped,linked;
    volatile String stopReason="";
    volatile String archive;
    volatile boolean hasFile,hasCache;
    int op=FILE,progress=-1,done;
    boolean bad,complete;
    long startNs;
    String state="正在检查本机文件",fileSource="local",summary="",note="";
    double checkMs;
    Runnable listener;
    private Controller(Context c){
        app=c;model=new File(app.getFilesDir(),"model.q8.gguf");
        cache=new AtomicFile(new File(app.getFilesDir(),"recent.json"));
        power=app.getSystemService(PowerManager.class);mem=app.getSystemService(ActivityManager.class);
        power.addThermalStatusListener(level->{if(level>=PowerManager.THERMAL_STATUS_SEVERE)main.post(()->release("thermal"));});
        scan(null);
    }
    static long now(){return System.nanoTime();}
    static double since(long then){return (now()-then)/1e6;}
    static String fmt(String s,Object...args){return String.format(Locale.ROOT,s,args);}
    void bind(Runnable r){listener=r;refresh();}
    void unbind(Runnable r){
        if(listener!=r)return;
        listener=null;screen=null;
        if(op==RUN)release("background");
    }
    void refresh(){if(listener!=null)listener.run();}
    void fail(String message){op=IDLE;bad=true;state=message;progress=-1;refresh();}
    void begin(int task,String message){
        op=task;stopped=false;stopReason="";bad=false;startNs=now();
        state=message;progress=-1;note="";refresh();
    }
    static byte[] readSmall(InputStream stream)throws Exception{
        try(InputStream in=stream;ByteArrayOutputStream bytes=new ByteArrayOutputStream()){
            byte[] buf=new byte[16384];int n;
            while((n=in.read(buf))!=-1){bytes.write(buf,0,n);if(bytes.size()>2000000)throw new IOException("too_large");}
            return bytes.toByteArray();
        }
    }
    boolean verify(InputStream input,File tmp)throws Exception{
        MessageDigest d=MessageDigest.getInstance("SHA-256");long count=0;int previous=-1;
        try(InputStream in=input;FileOutputStream out=tmp==null?null:new FileOutputStream(tmp)){
            if(in==null)return false;
            byte[] buf=new byte[262144];int n;
            while((n=in.read(buf))!=-1){
                count+=n;if(count>Engine.SIZE)return false;
                if(out!=null)out.write(buf,0,n);d.update(buf,0,n);
                int pc=(int)(count*100/Engine.SIZE);
                if(pc>=previous+2){previous=pc;main.post(()->{progress=pc;refresh();});}
            }
            if(out!=null)out.getFD().sync();
        }
        StringBuilder hex=new StringBuilder();for(byte b:d.digest())hex.append(fmt("%02x",b&255));
        return count==Engine.SIZE&&Engine.SHA.equals(hex.toString());
    }
    void scan(Uri uri){
        if(uri!=null&&op!=IDLE)return;
        begin(FILE,uri!=null?"正在导入并校验模型":"正在校验本机文件");
        worker.execute(()->{
            File temp=new File(app.getFilesDir(),"weights.part");
            try{
                if(plan==null)plan=new JSONObject(new String(readSmall(app.getAssets().open("plan.json")),StandardCharsets.UTF_8)).getJSONArray("eval");
                if(uri==null){temp.delete();
                    try{String raw=new String(cache.readFully(),StandardCharsets.UTF_8);readHeader(raw);archive=raw;hasCache=true;}catch(FileNotFoundException ignored){}
                    catch(Exception ignored){hasCache=false;}}
                long tick=now();boolean ok=false;
                if(uri!=null){
                    if(app.getFilesDir().getUsableSpace()<Engine.SIZE+33554432L)throw new IOException("space");
                    if(!verify(app.getContentResolver().openInputStream(uri),temp))throw new IOException("hash");
                    if(!temp.renameTo(model))throw new IOException("copy");
                    ok=true;
                }else if(model.isFile()){
                    ok=model.length()==Engine.SIZE&&verify(new FileInputStream(model),null);
                    if(!ok)throw new IOException("hash");
                }
                hasFile=ok;checkMs=ok?since(tick):0;fileSource=uri==null?"local":"import";
                main.post(()->{
                    op=IDLE;progress=-1;
                    state=hasFile?"模型已校验":"需要导入模型";
                    if(archive!=null)restoreHeader();refresh();
                });
            }catch(Exception e){
                final String msg="space".equals(e.getMessage())?"空间不足，请至少预留 1.2 GB。":
                    "hash".equals(e.getMessage())?"模型不匹配，请选择原版 Q8_0 文件。":"文件读取失败，请重新选择。";
                main.post(()->{hasFile=false;fail(msg);});
            }finally{temp.delete();}
        });
    }
    int heat(){return power.getCurrentThermalStatus();}
    void guard()throws Exception{
        if(stopped)throw new IOException("stopped");
        if(heat()>=PowerManager.THERMAL_STATUS_SEVERE)throw new IOException("thermal");
        ActivityManager.MemoryInfo info=new ActivityManager.MemoryInfo();mem.getMemoryInfo(info);
        if(info.lowMemory)throw new IOException("memory");
    }
    JSONObject sensors()throws Exception{
        Intent b=app.registerReceiver(null,new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
        return new JSONObject().put("app_trace",android.os.Trace.isEnabled()).put("thermal",heat()).put("power_save",power.isPowerSaveMode())
            .put("battery_tenth_c",b==null?-999:b.getIntExtra(BatteryManager.EXTRA_TEMPERATURE,-999))
            .put("plugged",b==null?-1:b.getIntExtra(BatteryManager.EXTRA_PLUGGED,-1));
    }
    JSONObject device()throws Exception{
        JSONObject d=sensors().put("model",Build.MODEL).put("api",Build.VERSION.SDK_INT).put("abi",Build.SUPPORTED_ABIS[0]);
        if(Build.VERSION.SDK_INT>=31)d.put("soc",Build.SOC_MODEL);
        return d;
    }
    static String describe(JSONObject s)throws Exception{
        return fmt("首题（含加载）    %.1f ms\n连续 100 题    中位 %.1f ms\nP95    %.1f ms    ·    最慢 %.1f ms\n达到 500 ms    %d 次",
            s.getDouble("first_ms"),s.getDouble("p50_ms"),s.getDouble("p95_ms"),s.getDouble("max_ms"),s.getInt("ge500"));
    }
    String cachedSummary="",cachedState="";
    int cachedCount;
    boolean cachedComplete;
    void readHeader(String raw)throws Exception {
        JSONObject info=new JSONObject(raw);
        Record.need(Record.SCHEMA.equals(info.getString("schema")));
        cachedCount=info.getInt("count");cachedComplete="complete".equals(info.getString("status"))&&cachedCount==Record.N;
        cachedSummary=cachedComplete?describe(info.getJSONObject("summary")):"暂存的是未完成记录，仅供排查。";
        cachedState=cachedComplete?"已恢复上次完整记录":"已恢复中断记录";
    }
    void restoreHeader(){
        if(cachedState.isEmpty())return;
        state=cachedState;summary=cachedSummary;done=cachedCount;complete=cachedComplete;bad=!complete;
    }
    void persist(String json)throws Exception{
        FileOutputStream stream=null;
        try{
            stream=cache.startWrite();stream.write(json.getBytes(StandardCharsets.UTF_8));cache.finishWrite(stream);
            hasCache=true;
        }catch(Exception e){if(stream!=null)cache.failWrite(stream);throw e;}
    }
    interface Display {void paint(Record.Request q,Runnable committed);}
    Display screen;
    Record trial;
    long created;
    int epoch;
    double lastMs;
    void start(long submit){
        if(op!=IDLE||!hasFile||listener==null||screen==null)return;
        done=0;summary="";complete=false;trial=null;epoch++;lastMs=0;created=System.currentTimeMillis();
        begin(RUN,"首题 · 加载模型并构建前缀");startNs=submit;
        dispatch(submit);
    }
    void dispatch(long submit){
        if(op!=RUN)return;
        if(stopped){worker.execute(()->finish(stopReason));return;}
        Record.Request q=new Record.Request(done,submit);
        if(done>0){state=fmt("连续请求   %03d / 100",done);refresh();}
        int token=epoch;
        q.stamp(1);worker.execute(()->process(q,token));
    }
    void process(Record.Request q,int token){
        q.stamp(2);
        try{
            if(q.index==0){
                trial=new Record(true,device(),fileSource,checkMs,q.ns[0],created);
                guard();Engine.close();linked=true;
            }
            guard();
            trial.infer(q,model.getAbsolutePath(),plan,heat());
            if(stopped)throw new IOException("stopped");
            CountDownLatch latch=new CountDownLatch(1);
            q.stamp(6);
            main.post(()->{
                q.stamp(7);
                if(epoch!=token||op!=RUN||stopped||screen==null){latch.countDown();return;}
                try{screen.paint(q,()->{q.stamp(10);latch.countDown();});}
                catch(RuntimeException e){q.visible=false;latch.countDown();}
            });
            for(int k=0;k<50&&!stopped;k++)if(latch.await(100,TimeUnit.MILLISECONDS))break;
            if(stopped)throw new IOException("stopped");
            if(latch.getCount()!=0||!q.visible)throw new IOException("frame");
            trial.accept(q);
            int count=q.index+1;
            if(q.index%20==0){
                trial.observe(sensors());
                if(count<Record.N)try{persist(trial.snapshot("checkpoint"));}catch(Exception ex){throw new IOException("write");}
            }
            guard();
            if(count==Record.N){trial.summarize();finish("complete");return;}
            main.post(()->{
                if(token!=epoch||op!=RUN)return;
                done=count;lastMs=q.duration(0,10);
                main.postDelayed(()->{if(token==epoch&&op==RUN)dispatch(now());},Record.GAP);
            });
        }catch(Exception|LinkageError e){
            String why=e.getMessage();
            if(trial!=null)try{trial.meta.put("failure",Arrays.asList("frame","memory","thermal","write","stopped","cancelled","protocol","graph","graph_count","worker_mismatch","threads_not_set","model_load","wrong_model","context").contains(why)?why:"other");}catch(Exception ignored){}
            finish(stopped?stopReason:Arrays.asList("frame","memory","thermal","write").contains(why)?why:"error");
        }
    }
    void finish(String result){
        boolean stored=false,captured=false;
        if(linked){Engine.close();linked=false;}
        if(trial!=null)try{
            String raw=trial.snapshot(result);readHeader(raw);archive=raw;
            captured=true;persist(raw);stored=true;
        }catch(Exception ignored){}
        trial=null;
        final boolean wrote=stored,ok=captured;
        main.post(()->{
            op=IDLE;progress=-1;
            if(archive!=null)restoreHeader();
            if("complete".equals(result)&&complete&&ok){
                state="已完成 · 101 / 101";bad=false;
                note=wrote?"记录已暂存。请导出 ZIP 进行复核。":"无法暂存，请保持应用开启并立即导出。";
            }else{
                state=message(result);bad=true;
                note=archive==null?"本次没有可导出的数据。":complete?"可导出上次完整记录。":"可导出中断记录供排查。";
            }
            refresh();
        });
    }
    static String message(String why){
        if("frame".equals(why))return "结果帧未确认，请导出中断记录";
        if("thermal".equals(why))return "温度过高，测试已停止";
        if("memory".equals(why))return "可用内存不足，测试已停止";
        if("background".equals(why))return "应用切至后台，测试已停止";
        if("user".equals(why))return "已停止并释放模型";
        if("write".equals(why))return "暂存失败，请检查剩余空间";
        return "测试中断，请导出已有记录";
    }
    void release(String reason){
        if(op!=RUN||stopped)return;
        stopReason=reason;stopped=true;
        if(linked)Engine.cancel();
        state="正在停止并释放";refresh();
    }
    boolean canSave(){return archive!=null;}
    void save(Uri dest){
        if(op!=IDLE||!canSave())return;
        String before=state;boolean oldBad=bad;
        begin(SAVE,"正在导出 ZIP");
        worker.execute(()->{
            try{
                try(OutputStream out=app.getContentResolver().openOutputStream(dest,"wt")){
                    if(out==null)throw new IOException();Record.exportZip(archive,out);
                }
                main.post(()->{op=IDLE;bad=oldBad;state=before;note="ZIP 已保存，请回传原文件。";refresh();});
            }catch(Exception e){main.post(()->fail("保存失败，请重新选择位置。"));}
        });
    }
}
