package org.ducksidian.capture;

import android.content.SharedPreferences;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import java.io.*;
import java.util.concurrent.*;
import java.util.function.BooleanSupplier;

/** Only the physical gesture controls recording. The network runs after the microphone stops. */
final class Voice {
    static final int RATE=Speech.RATE;
    static final ExecutorService worker=Executors.newFixedThreadPool(2);
    static final Handler ui=new Handler(Looper.getMainLooper());
    final File pcm;
    final AudioRecord mic;
    final long start;
    volatile int peak;
    volatile boolean ended;
    volatile boolean failed;
    private final Thread reader;

    interface Done {void result(String words,String issue);}
    Voice(File file)throws IOException {
        int min=AudioRecord.getMinBufferSize(RATE,AudioFormat.CHANNEL_IN_MONO,AudioFormat.ENCODING_PCM_16BIT);
        if(min<=0)throw new IOException();
        pcm=file;
        AudioRecord active=null;
        try{
            active=new AudioRecord(MediaRecorder.AudioSource.MIC,RATE,AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,Math.max(8192,min*2));
            if(active.getState()!=AudioRecord.STATE_INITIALIZED)throw new IOException();
            active.startRecording();
            if(active.getRecordingState()!=AudioRecord.RECORDSTATE_RECORDING)throw new IOException();
        }catch(IOException|RuntimeException e){
            if(active!=null)active.release();
            pcm.delete();throw e;
        }
        mic=active;
        start=SystemClock.elapsedRealtime();
        reader=new Thread(this::read,"Duck microphone");
        reader.start();
    }
    private void read(){
        byte[] buffer=new byte[640];
        try(OutputStream out=new BufferedOutputStream(new FileOutputStream(pcm))){
            while(!ended){
                int n=mic.read(buffer,0,buffer.length,AudioRecord.READ_BLOCKING);
                if(n<=0){if(!ended)failed=true;break;}
                int max=0;
                for(int i=1;i<n;i+=2)
                    max=Math.max(max,Math.abs((buffer[i]<<8)|(buffer[i-1]&255)));
                peak=Math.max(max,peak*3/4);
                out.write(buffer,0,n);
            }
        }catch(IOException|RuntimeException e){failed=true;}
        finally {mic.release();}
    }
    void stop(){
        if(ended)return;
        ended=true;
        try {mic.stop();}catch(IllegalStateException ignored){}
    }
    void finish(SharedPreferences prefs,String entered,BooleanSupplier cancelled,Done done){
        stop();
        send(this,pcm,prefs,entered,cancelled,done);
    }
    void discard(){
        stop();
        worker.execute(()->{
            try{reader.join();}catch(InterruptedException ex){Thread.currentThread().interrupt();}
            pcm.delete();
        });
    }
    static void send(Voice capture,File file,SharedPreferences prefs,String entered,
                     BooleanSupplier cancelled,Done done){
        worker.execute(()->{
            try{
                if(capture!=null)capture.reader.join();
                if(cancelled.getAsBoolean()){file.delete();return;}
                if(capture!=null && capture.failed){
                    file.delete();
                    ui.post(()->done.result("","Ошибка микрофона · впиши название"));
                    return;
                }
                if(file.length()<6400){
                    file.delete();
                    ui.post(()->done.result("","Слишком коротко · удерживай кнопку"));
                    return;
                }
                String key=Vision.credential(prefs,2,entered);
                if(cancelled.getAsBoolean()){file.delete();return;}
                String words=Speech.transcribe(file,key);
                ui.post(()->done.result(words,""));
            }catch(Exception e){
                String issue=Vision.problem(e);
                ui.post(()->done.result("",issue));
            }
        });
    }
}
