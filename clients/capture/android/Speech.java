package org.ducksidian.capture;

import org.json.JSONObject;
import java.io.*;
import java.net.*;
import java.nio.*;
import java.nio.charset.StandardCharsets;
import java.util.UUID;

/** MiniMax speech-to-text. Stream signed 16-bit mono samples as a WAV multipart part. */
final class Speech {
    static final int RATE=16000;
    static final String URL_ASR="https://api.minimax.io/v1/speech_to_text";

    static String transcribe(File pcm,String key)throws IOException{
        return post((HttpURLConnection)new URL(URL_ASR).openConnection(),pcm,key);
    }
    static String post(HttpURLConnection connection,File pcm,String key)throws IOException{
        long size=pcm.length();
        if(size<6400)throw new Replies.Issue("Запись слишком короткая · удерживай кнопку");
        if(size>500L*RATE*2)throw new Replies.Issue("Запись длиннее 500 секунд · введи подсказку");
        if(size%2!=0)throw new Replies.Issue("Запись повреждена · введи подсказку");
        String boundary="Duck"+UUID.randomUUID().toString().replace("-","");
        byte[] head=("--"+boundary+"\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nasr-1.0\r\n"+
            "--"+boundary+"\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\njson\r\n"+
            "--"+boundary+"\r\nContent-Disposition: form-data; name=\"file\"; filename=\"speech.wav\"\r\n"+
            "Content-Type: audio/wav\r\n\r\n").getBytes(StandardCharsets.US_ASCII);
        byte[] tail=("\r\n--"+boundary+"--\r\n").getBytes(StandardCharsets.US_ASCII);
        ByteBuffer wav=ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN);
        wav.put("RIFF".getBytes(StandardCharsets.US_ASCII)).putInt((int)size+36)
           .put("WAVEfmt ".getBytes(StandardCharsets.US_ASCII)).putInt(16).putShort((short)1)
           .putShort((short)1).putInt(RATE).putInt(RATE*2).putShort((short)2).putShort((short)16)
           .put("data".getBytes(StandardCharsets.US_ASCII)).putInt((int)size);
        try{
            connection.setInstanceFollowRedirects(false);
            connection.setConnectTimeout(10000);connection.setReadTimeout(35000);
            connection.setRequestMethod("POST");connection.setDoOutput(true);
            connection.setRequestProperty("Authorization","Bearer "+key);
            connection.setRequestProperty("language","ru");
            connection.setRequestProperty("Content-Type","multipart/form-data; boundary="+boundary);
            connection.setFixedLengthStreamingMode(head.length+44+(int)size+tail.length);
            byte[] buf=new byte[16384];
            try(InputStream input=new FileInputStream(pcm);OutputStream out=connection.getOutputStream()){
                out.write(head);out.write(wav.array());
                int n;
                while((n=input.read(buf))!=-1)out.write(buf,0,n);
                out.write(tail);
            }
            int status=connection.getResponseCode();
            if(status==400||status==413||status==422)
                throw new Replies.Issue("MiniMax отклонил запись · код "+status);
            if(status==404||status==403)throw new Replies.Issue("Нет доступа к MiniMax ASR · проверь тариф и ключ");
            if(status!=200)throw Replies.failure(status,0);
            ByteArrayOutputStream body=new ByteArrayOutputStream();
            try(InputStream input=connection.getInputStream()){
                int n;
                while((n=input.read(buf))!=-1){
                    if(body.size()+n>1048576)throw new Replies.Issue("Слишком длинный ответ MiniMax ASR");
                    body.write(buf,0,n);
                }
            }
            JSONObject result=Replies.envelope(status,body.toString("UTF-8"));
            Object text=result.opt("text");
            if(!(text instanceof String)||((String)text).trim().isEmpty())
                throw new Replies.Issue("MiniMax не разобрал речь · проверь микрофон");
            return ((String)text).trim().replaceAll("\\s+"," ");
        }finally{connection.disconnect();}
    }
}
