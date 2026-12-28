package org.ducksidian.capture;

import org.json.*;
import java.util.*;
import java.io.*;
import java.util.zip.ZipFile;
import java.net.*;
import java.nio.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;

/** Host-side checks using the same JSON API as the Android client. No network or API key. */
public class CaptureRepliesTest {
    interface Call {void run() throws Exception;}
    static void check(boolean ok) {
        if(!ok)throw new AssertionError();
    }
    static void error(String expected,Call task)throws Exception{
        try{task.run();throw new AssertionError(expected);}
        catch(Replies.Issue ex){check(ex.getMessage().contains(expected));}
    }
    static JSONObject response(Object answer,String reason)throws Exception{
        JSONObject msg=new JSONObject().put("reasoning_content","{\"name\":\"hidden\"}").put("content",answer);
        JSONObject choice=new JSONObject().put("message",msg).put("finish_reason",reason);
        return new JSONObject().put("choices",new JSONArray().put(choice));
    }
    static class Fake extends HttpURLConnection {
        final ByteArrayOutputStream sent=new ByteArrayOutputStream();
        int response=200;
        String body="{\"text\":\"  Свитч  TP-Link на 8 портов  \",\"duration\":2.51}";
        Fake()throws Exception{super(new URL(Speech.URL_ASR));}
        public void disconnect(){}
        public boolean usingProxy(){return false;}
        public void connect(){}
        public int getResponseCode(){return response;}
        public OutputStream getOutputStream(){return sent;}
        public InputStream getInputStream(){return new ByteArrayInputStream(body.getBytes(StandardCharsets.UTF_8));}
        int expectedBytes(){return fixedContentLength;}
    }
    static void speech()throws Exception{
        File pcm=File.createTempFile("duck-test-",".pcm");
        try{
            byte[] samples=new byte[32000];
            new Random(17).nextBytes(samples);
            Files.write(pcm.toPath(),samples);
            Fake test=new Fake();
            check(Speech.post(test,pcm,"dummy").equals("Свитч TP-Link на 8 портов"));
            check(!test.getInstanceFollowRedirects() && test.getRequestMethod().equals("POST"));
            check("ru".equals(test.getRequestProperty("language")));
            check("Bearer dummy".equals(test.getRequestProperty("Authorization")));
            String boundary="--"+test.getRequestProperty("Content-Type").split("boundary=")[1];
            byte[] data=test.sent.toByteArray();
            check(data.length==test.expectedBytes());
            String body=new String(data,StandardCharsets.ISO_8859_1);
            check(body.startsWith(boundary) && body.endsWith(boundary+"--\r\n"));
            check(body.contains("name=\"model\"\r\n\r\nasr-1.0\r\n"));
            check(body.contains("name=\"response_format\"\r\n\r\njson\r\n"));
            check(body.contains("name=\"file\"; filename=\"speech.wav\""));
            int start=body.indexOf("RIFF");
            ByteBuffer wav=ByteBuffer.wrap(data,start,44).slice().order(ByteOrder.LITTLE_ENDIAN);
            check(wav.getInt(4)==samples.length+36 && body.startsWith("WAVEfmt ",start+8));
            check(wav.getShort(22)==1 && wav.getInt(24)==16000 && wav.getShort(34)==16);
            check(body.startsWith("data",start+36) && wav.getInt(40)==samples.length);
            check(Arrays.equals(samples,Arrays.copyOfRange(data,start+44,start+44+samples.length)));
            test.body="{\"text\":\" \"}";
            error("не разобрал",()->Speech.post(test,pcm,"dummy"));
            test.response=401;
            error("Ключ",()->Speech.post(test,pcm,"dummy"));
            test.response=402;
            error("баланс",()->Speech.post(test,pcm,"dummy"));
            test.response=403;
            error("доступа",()->Speech.post(test,pcm,"dummy"));
            test.response=429;
            error("Лимит",()->Speech.post(test,pcm,"dummy"));
            Files.write(pcm.toPath(),new byte[1200]);
            error("короткая",()->Speech.post(test,pcm,"dummy"));
        }finally{pcm.delete();}
    }
    static void checkApk(String apk)throws Exception{
        try(ZipFile zip=new ZipFile(apk)){
            for(String abi:new String[]{"arm64-v8a","armeabi-v7a"})
                for(String lib:new String[]{"libopencv_java4.so","libc++_shared.so"})
                    check(zip.getEntry("lib/"+abi+"/"+lib)!=null);
            check(zip.getEntry("assets/ru.xz")==null);
            check(zip.stream().noneMatch(entry->entry.getName().contains("vosk")||entry.getName().contains("jnidispatch")));
        }
        System.out.println("Android OpenCV libraries OK, no bundled speech engine");
    }
    public static void main(String[] args)throws Exception{
        String raw="{\"name\":\"TP-Link\",\"qty\":1}";
        String fence="\u0060\u0060\u0060";
        check("TP-Link".equals(Replies.card(response("<think>{\"name\":\"hidden\"}</think>\n"+
            fence+"json\n"+raw+"\n"+fence,"stop")).getString("name")));
        JSONArray parts=new JSONArray().put(new JSONObject().put("text",raw));
        check(Replies.card(response(parts,"stop")).getInt("qty")==1);
        error("Нет названия",()->Replies.card(response("{\"name\":\" \"}","stop")));
        error("пустой",()->Replies.card(response(JSONObject.NULL,"stop")));
        error("Лимит ответа",()->Replies.card(response("{\"name\":\"","length")));
        error("без карточки",()->Replies.card(response("Похоже на коробку","stop")));
        error("ключ",()->Replies.envelope(401,"not authorized"));
        error("баланс",()->Replies.envelope(200,"{\"base_resp\":{\"status_code\":1008}}"));
        error("Тариф",()->Replies.envelope(400,"{\"error\":{\"code\":\"2061\"}}"));
        error("Модель недоступна",()->Replies.envelope(404,"{\"error\":{\"code\":2022}}"));
        error("Ключ не принят",()->Replies.envelope(200,"{\"base_resp\":{\"status_code\":2049}}"));
        error("Лимит",()->Replies.envelope(429,"{}"));
        error("Каталог",()->Replies.models(new JSONObject()));
        JSONObject catalog=Replies.envelope(200,"{\"data\":[{\"id\":\"M1\"},{\"id\":\"M1\"},\"M2\",\"bad id\"]}");
        check(Replies.models(catalog).equals(Arrays.asList("M1","M2")));
        check(Replies.models(new JSONObject("{\"models\":[{\"name\":\"M3.1\"}]}")).get(0).equals("M3.1"));
        JSONObject details=new JSONObject().put("model","TEST-123").put("specs","10/100 Мбит/с")
            .put("label","read").put("notes","8 портов");
        check(!Replies.unclear(details) && Replies.parameters(details).equals("TEST-123 · 10/100 Мбит/с · 8 портов"));
        details.put("label","unclear");
        check(Replies.unclear(details) && !Replies.parameters(details).contains("TEST-123"));
        check(Replies.parameters(new JSONObject().put("model",JSONObject.NULL)).isEmpty());
        speech();
        System.out.println("Replies, model lists, ASR upload and error handling OK");
        if(args.length>0)checkApk(args[0]);
    }
}
