package org.minilab.e2e29;
import org.json.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.zip.*;

// One manual submission with an unloaded engine. Then T001 ... T100 with a live prefix.
final class Record {
    static final String SCHEMA="minilab.p2-9/v1";
    static final int N=101,GAP=120;
    static final String[] LABELS={"库存查询","预约查询","打卡记录","拒绝执行","其他意图"};
    static final String[] TIMES={"submit","enqueue","worker","prepare","infer","returned","post","ui","bound","draw","commit"};
    static final class Request {
        final int index,id;
        final long[] ns=new long[TIMES.length];
        JSONObject result;
        String text,answer;
        volatile boolean visible;
        Request(int i,long start){index=i;id=i==0?3:i;ns[0]=start;}
        String code(){return fmt("T%03d",id);}
        void stamp(int part){ns[part]=System.nanoTime();}
        double duration(int lo,int hi){return (ns[hi]-ns[lo])/1e6;}
    }
    static void need(boolean b)throws IOException{if(!b)throw new IOException("protocol");}
    static String fmt(String s,Object...args){return String.format(Locale.ROOT,s,args);}
    final JSONObject meta=new JSONObject();
    final JSONArray rows=new JSONArray(),samples=new JSONArray();
    final long origin;
    final boolean phone;
    Record(boolean onPhone,JSONObject device,String source,double fileMs,long zero,long created)throws Exception{
        phone=onPhone;origin=zero;
        meta.put("schema",SCHEMA).put("scope",phone?"android":"desktop").put("app","0.11.0").put("gap_ms",phone?GAP:0)
            .put("ubatch",32).put("threads",8).put("weight_sha256",Engine.SHA).put("file_source",source)
            .put("file_check_ms",fileMs).put("device",device).put("created_ms",created).put("samples",samples).put("rows",rows)
            .put("endpoint",phone?"draw_and_frame_commit":"jni_only");
    }
    void checkGraphs(JSONObject item,int graphs)throws Exception{
        need(item.getInt("threads")==8&&item.getInt("cpu_graph")==graphs&&item.getInt("cpu_mat")==217*graphs);
        JSONArray teams=item.getJSONArray("teams");need(teams.length()==graphs);
        for(int i=0;i<graphs;i++){
            JSONArray t=teams.getJSONArray(i);need(t.getInt(0)==8&&t.getInt(1)==8&&t.getInt(2)==255);
        }
    }
    void observe(JSONObject d)throws Exception{
        samples.put(d.put("after",rows.length()).put("at_ns",System.nanoTime()-origin));
    }
    void infer(Request r,String model,JSONArray plan,int heat)throws Exception{
        need(r.index==rows.length()&&r.index<N);
        boolean first=r.index==0;
        r.stamp(3);
        if(first){
            JSONObject load=Engine.load(model,32);load.remove("pid");meta.put("load",load);
            need(load.getInt("ubatch")==32&&load.getInt("threads")==8&&load.getInt("ctx")==512&&load.getInt("prefix")==67);
            JSONObject st=Engine.select(8);need(st.getInt("decode")==8&&st.getInt("batch")==8);meta.put("readback",st);
        }
        JSONArray q=plan.getJSONArray(r.id-1);need(q.getString(0).equals(r.code()));
        r.text=q.getString(1);
        r.stamp(4);
        JSONObject o=Engine.measure(r.text,first);
        r.stamp(5);
        JSONObject a=o.getJSONObject("answer"),p=o.optJSONObject("prefix");
        need((p!=null)==first&&o.getInt("generation")==1);
        if(first){checkGraphs(p,3);need(p.getInt("tokens")==67);}
        checkGraphs(a,1);
        need(a.getInt("seq")==r.index+1&&a.getInt("reused")==67&&a.getInt("remaining")==67);
        int n=a.getInt("evaluated");need(n>0&&n<=32&&a.getInt("tokens")==n+67);
        a.put("id",r.code());
        r.answer=r.code()+"  ·  "+LABELS[a.getInt("linear")];
        r.result=o.put("index",r.index).put("stage",first?"first":"hit").put("trigger",phone?(first?"button":"auto"):"host")
            .put("thermal",heat).put("processed",n+(first?67:0)).put("carried",first?0:67)
            .put("combined_ms",a.getDouble("ms")+(first?p.getDouble("ms"):0)).put("jni_ms",r.duration(4,5));
    }
    void accept(Request r)throws Exception{
        need(rows.length()==r.index);
        JSONObject stamps=new JSONObject();
        for(int j=0;j<(phone?11:6);j++){
            need(r.ns[j]>=origin&&(j==0||r.ns[j]>=r.ns[j-1]));
            stamps.put(TIMES[j],r.ns[j]-origin);
        }
        if(phone){
            need(r.visible);
            r.result.put("result_text",r.answer).put("draw_verified",true).put("e2e_ms",r.duration(0,10));
        }
        rows.put(r.result.put("time_ns",stamps));
    }
    void summarize()throws Exception{
        need(rows.length()==N);
        JSONObject s=new JSONObject().put("hits",N-1);
        if(phone){
            double[] hit=new double[N-1];int slow=0;
            for(int i=1;i<N;i++){hit[i-1]=rows.getJSONObject(i).getDouble("e2e_ms");if(hit[i-1]>=500)slow++;}
            Arrays.sort(hit);
            s.put("first_ms",rows.getJSONObject(0).getDouble("e2e_ms")).put("p50_ms",(hit[49]+hit[50])/2)
                .put("p95_ms",hit[94]).put("max_ms",hit[99]).put("ge500",slow);
        }
        meta.put("summary",s);
    }
    String snapshot(String status)throws Exception{
        need(!status.equals("complete")||(rows.length()==N&&meta.has("summary")));
        return meta.put("status",status).put("count",rows.length()).put("elapsed_ns",System.nanoTime()-origin).toString();
    }
    static void exportZip(String json,OutputStream output)throws Exception{
        try(ZipOutputStream z=new ZipOutputStream(output)){
            z.putNextEntry(new ZipEntry("e2e.json"));z.write(json.getBytes(StandardCharsets.UTF_8));z.closeEntry();
        }
    }
}
