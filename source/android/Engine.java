package org.minilab.e2e29;
import org.json.*;
import java.nio.charset.StandardCharsets;
import java.io.IOException;

// All methods except cancel() are called by the same worker.
final class Engine {
    static final String SHA="0dc7638539067268774c275a14a6ec9c7e01f7eeb2cff606c8590361fa527e4c";
    static final long SIZE=1153529216L;
    static {System.loadLibrary("resident");}
    private static native String invoke(int op,int limit,byte[] bytes);
    static native void cancel();
    private static JSONObject call(int op,int limit,String value)throws Exception {
        String raw=invoke(op,limit,value==null?null:value.getBytes(StandardCharsets.UTF_8));
        if(raw==null)throw new IOException("jni");
        JSONObject result=new JSONObject(raw);
        if(result.has("error"))throw new IOException(result.getString("error"));
        return result;
    }
    static JSONObject load(String path,int ub)throws Exception{return call(1,ub,path);}
    static JSONObject select(int threads)throws Exception{return call(2,threads,null);}
    static JSONObject measure(String q,boolean fresh)throws Exception{return call(3,fresh?1:0,q);}
    static void close(){invoke(0,0,null);}
}
