package org.ducksidian.capture;

import android.content.*;
import android.graphics.*;
import android.os.*;
import android.util.AtomicFile;
import org.json.JSONObject;
import java.io.*;
import java.util.*;
import java.util.concurrent.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;

/** File-backed jobs. Only the main looper mutates Frame state; workers operate on snapshots. */
final class Library {
    private static Library instance;
    static Library get(Context c) {
        if(instance==null)instance=new Library(c.getApplicationContext());
        return instance;
    }

    final SharedPreferences prefs;
    final File base, exports;
    final Handler main=new Handler(Looper.getMainLooper());
    final ExecutorService photos=Executors.newSingleThreadExecutor();
    final ExecutorService network=Executors.newFixedThreadPool(2);
    final ExecutorService disk=Executors.newSingleThreadExecutor();
    final List<Frame> frames=new ArrayList<>();
    Runnable notify;
    String batch;
    String warning="";

    final class Frame {
        final String id;
        String group=batch, name="", hint="", category="", kind="item", notes="", problem="", measure="";
        String phase="Сохраняю", background=prefs.getString("background","");
        float scale=prefs.getFloat("scale",0);
        int qty=1;
        volatile int revision;
        volatile boolean deleted;
        boolean listening, processed, ready, cropped, skip, packed, missedVoice, clean=prefs.getBoolean("clean",true);
        String voiceIssue="";
        int[] manual, bounds;
        boolean modernCrop, hasDetail;
        File audio(){return new File(base,id+".pcm");}
        void forgetAudio(){disk.execute(()->audio().delete());}
        File raw(){return new File(base,id+"-raw.jpg");}
        File photo(){return new File(base,id+".jpg");}
        File meta(){return new File(base,id+".json");}
        File thumb(){return new File(base,id+"-sm.jpg");}
        String label(){return !name.isEmpty()?name:!hint.isEmpty()?hint:"Кадр без названия";}
        String status(){return skip?"Пропущен":packed?"Уже в ZIP":ready?"Готово":!problem.isEmpty()?problem:phase;}
        Frame(){id=UUID.randomUUID().toString().replace("-","");}
        Frame(String key){id=key;}
        Frame(JSONObject j)throws Exception {
            id=j.getString("id");group=j.getString("group");
            name=j.getString("name");hint=j.optString("hint");category=j.optString("category");
            kind=j.optString("kind","item");qty=j.optInt("qty",1);notes=j.optString("notes");
            background=j.optString("background");scale=(float)j.optDouble("scale",0);
            skip=j.optBoolean("skip");ready=j.optBoolean("ready");processed=j.optBoolean("processed");
            packed=j.optBoolean("packed");missedVoice=j.optBoolean("missedVoice");
            measure=j.optString("measure");clean=j.optBoolean("clean");cropped=j.optBoolean("cropped");
            if(j.has("left"))manual=new int[]{j.getInt("left"),j.getInt("top"),j.getInt("right"),j.getInt("bottom")};
            if(j.has("cropX"))bounds=new int[]{j.getInt("cropX"),j.getInt("cropY"),j.getInt("cropR"),j.getInt("cropB")};
            modernCrop=j.optBoolean("modernCrop");
            hasDetail=j.optBoolean("hasDetail");
            problem=j.optString("problem");
            voiceIssue=j.optString("voiceIssue");
            if(problem.equals("Неясный ответ модели"))problem="Не удалось прочитать старый ответ · повтори анализ";
            phase=j.optString("phase");
            if(!photo().isFile())processed=ready=false;
            if(!processed || (!ready && problem.isEmpty()))problem="Прервано · повтори";
            if(audio().isFile() && !ready && hint.isEmpty()){
                voiceIssue="Запись сохранена · повтори диктовку";
                missedVoice=true;problem=voiceIssue;
            }
        }
        JSONObject row() throws Exception {
            String description=Vision.clean(measure.isEmpty()?notes:measure+". "+notes,200);
            return new JSONObject().put("id",id).put("name",name).put("category",category)
                .put("qty",qty).put("kind",kind).put("notes",description);
        }
        void save() {
            if(deleted)return;
            try {
                JSONObject j=row().put("notes",notes).put("group",group).put("hint",hint)
                    .put("scale",scale).put("measure",measure).put("background",background)
                    .put("skip",skip).put("packed",packed).put("missedVoice",missedVoice)
                    .put("ready",ready).put("problem",problem).put("phase",phase)
                    .put("modernCrop",modernCrop).put("hasDetail",hasDetail)
                    .put("voiceIssue",voiceIssue).put("processed",processed).put("cropped",cropped).put("clean",clean);
                if(manual!=null)j.put("left",manual[0]).put("top",manual[1]).put("right",manual[2]).put("bottom",manual[3]);
                if(bounds!=null)j.put("cropX",bounds[0]).put("cropY",bounds[1]).put("cropR",bounds[2]).put("cropB",bounds[3]);
                byte[] bytes=j.toString().getBytes(StandardCharsets.UTF_8);
                disk.execute(()->{
                    try {write(meta(),bytes);}
                    catch(IOException e){main.post(()->{warning="Ошибка сохранения · проверь память";refresh();});}
                });
            }catch(Exception e){warning="Не удалось записать карточку";}
            refresh();
        }
    }

    private Library(Context c) {
        // A killed process may leave unfinished recordings. Never reuse them for another frame.
        File[] stale=c.getCacheDir().listFiles((dir,name)->name.startsWith("voice-") && name.endsWith(".pcm"));
        if(stale!=null)for(File file:stale)file.delete();
        // Only the unpacked speech model from 1.1. Files.walk does not follow symlinks.
        File obsolete=new File(c.getFilesDir(),"speech-ru-022");
        if(obsolete.isDirectory())disk.execute(()->{
            try(java.util.stream.Stream<java.nio.file.Path> paths=Files.walk(obsolete.toPath())){
                paths.sorted(Comparator.reverseOrder()).forEach(path->path.toFile().delete());
            }catch(IOException|RuntimeException ignored){}
        });
        prefs=c.getSharedPreferences("capture",Context.MODE_PRIVATE);
        base=new File(c.getFilesDir(),"frames");base.mkdirs();
        exports=new File(c.getFilesDir(),"exports");exports.mkdirs();
        batch=prefs.getString("batch","1");
        String[] ids=prefs.getString("index"+batch,"").split(",");
        for(String id:ids) if(id.matches("[a-f0-9]{32}")) {
            try {
                byte[] data=new AtomicFile(new File(base,id+".json")).readFully();
                frames.add(new Frame(new JSONObject(new String(data,StandardCharsets.UTF_8))));
            }catch(Exception e){
                Frame f=new Frame(id);
                f.problem="Прервано · повтори";
                frames.add(f);
            }
        }
    }

    void newBatch(){
        batch=UUID.randomUUID().toString();
        prefs.edit().putString("batch",batch).apply();
        for(Frame f:frames){f.deleted=true;f.revision++;}
        frames.clear();
        refresh();
    }
    void refresh(){if(notify!=null)notify.run();}
    void delete(Frame f){
        if(!frames.remove(f))return;
        f.deleted=true;f.revision++;
        StringBuilder index=new StringBuilder();
        for(Frame other:frames)index.append(other.id).append(',');
        prefs.edit().putString("index"+batch,index.toString()).apply();
        // Drain queued writes first. Late recognition can never revive the frame.
        photos.execute(()->disk.execute(()->{
            for(File file:new File[]{f.raw(),f.photo(),f.thumb(),f.meta(),f.audio()})new AtomicFile(file).delete();
        }));
        refresh();
    }
    void voice(Frame f,String spoken,String issue) {
        if(f.deleted || !f.listening)return;
        f.voiceIssue=issue;
        f.listening=false;
        f.hint=Vision.clean(spoken,180);
        f.missedVoice=f.hint.isEmpty();
        if(f.processed && f.problem.isEmpty())analyze(f);
        else f.save();
        if(!f.missedVoice)f.forgetAudio();
    }
    void retrySpeech(Frame f){
        if(f.deleted || f.listening)return;
        f.ready=false;f.listening=true;f.skip=false;f.problem="";f.phase="MiniMax · распознаю речь";
        ++f.revision;f.save();
        Voice.send(null,f.audio(),prefs,"",()->f.deleted,(words,issue)->{
            voice(f,words,issue);
            if(!f.deleted && !f.processed && issue.isEmpty())process(f);
            else if(!f.deleted && !f.processed){f.problem=issue;f.save();}
        });
    }
    static void write(File file,byte[] bytes)throws IOException{
        AtomicFile af=new AtomicFile(file);
        FileOutputStream out=af.startWrite();
        try {out.write(bytes);af.finishWrite(out);}
        catch(IOException e){af.failWrite(out);throw e;}
    }
    static byte[] jpeg(Bitmap b,int quality)throws IOException {
        ByteArrayOutputStream out=new ByteArrayOutputStream();
        if(!b.compress(Bitmap.CompressFormat.JPEG,quality,out))throw new IOException();
        return out.toByteArray();
    }
    static byte[] grab(byte[] yuv,int w,int h,int rotation)throws IOException {
        ByteArrayOutputStream out=new ByteArrayOutputStream();
        YuvImage y=new YuvImage(yuv,ImageFormat.NV21,w,h,null);
        if(!y.compressToJpeg(new Rect(0,0,w,h),96,out))throw new IOException();
        byte[] flat=out.toByteArray();
        Bitmap b=BitmapFactory.decodeByteArray(flat,0,flat.length);
        if(b==null)throw new IOException();
        Matrix m=new Matrix();m.setRotate(rotation);
        Bitmap vertical=Bitmap.createBitmap(b,0,0,w,h,m,true);
        byte[] bytes=jpeg(vertical,95);
        if(vertical!=b)vertical.recycle();b.recycle();
        return bytes;
    }
    void reference(byte[] yuv,int w,int h,int rotation,Runnable done) {
        photos.execute(()->{
            try {
                String file="table-"+System.currentTimeMillis()+".jpg";
                write(new File(base,file),grab(yuv,w,h,rotation));
                main.post(()->{prefs.edit().putString("background",file).remove("scale").apply();done.run();});
            }catch(Exception e){main.post(()->{warning="Не удалось снять фон";refresh();});}
        });
    }
    Frame shot(byte[] yuv,int w,int h,int rotation,boolean listen) {
        Frame f=new Frame();
        frames.add(f);
        prefs.edit().putString("index"+batch,prefs.getString("index"+batch,"")+f.id+",").apply();
        f.listening=listen;
        f.save();
        photos.execute(()->{
            try {
                write(f.raw(),grab(yuv,w,h,rotation));
                main.post(()->process(f));
            }catch(Exception e){main.post(()->{f.problem="Кадр не записан · пересними";f.save();});}
        });
        return f;
    }
    static int[] rgb(Bitmap b){
        int w=b.getWidth(),h=b.getHeight();
        int[] p=new int[w*h];
        b.getPixels(p,0,w,0,0,w,h);
        return p;
    }
    void process(Frame f){
        if(f.deleted)return;
        int version=++f.revision;
        f.packed=false;f.ready=false;f.processed=false;f.problem="";f.phase="Обработка фото";f.save();
        int[] manual=f.manual;
        boolean clean=f.clean;
        photos.execute(()->{
            try {
                Bitmap b=BitmapFactory.decodeFile(f.raw().getPath());
                if(b==null)throw new IOException();
                int w=b.getWidth(),h=b.getHeight();
                Bitmap ref=f.background.isEmpty()?null:BitmapFactory.decodeFile(new File(base,f.background).getPath());
                int[] comparison=ref!=null && ref.getWidth()==w && ref.getHeight()==h?rgb(ref):null;
                if(ref!=null)ref.recycle();
                Cutout c=new Cutout(rgb(b),w,h,comparison,clean && manual==null);
                b.recycle();
                int[] r=manual!=null?manual:new int[]{c.left,c.top,c.right,c.bottom};
                int cw=r[2]-r[0],ch=r[3]-r[1];
                Bitmap result=Bitmap.createBitmap(c.pixels,r[1]*w+r[0],w,cw,ch,Bitmap.Config.ARGB_8888);
                int max=Math.max(cw,ch);
                if(max>1440){
                    Bitmap small=Bitmap.createScaledBitmap(result,cw*1440/max,ch*1440/max,true);
                    result.recycle();result=small;
                }
                byte[] jpg=jpeg(result,94);
                if(jpg.length>2_000_000)jpg=jpeg(result,74);
                int longest=Math.max(result.getWidth(),result.getHeight());
                Bitmap icon=Bitmap.createScaledBitmap(result,Math.max(1,result.getWidth()*144/longest),
                    Math.max(1,result.getHeight()*144/longest),true);
                write(f.photo(),jpg);write(f.thumb(),jpeg(icon,82));icon.recycle();result.recycle();
                boolean ok=manual!=null || c.found;
                int ow=manual!=null?cw:c.objectWidth, oh=manual!=null?ch:c.objectHeight;
                String measure=ok && (manual==null || cw<w || ch<h) && f.scale>0 && comparison!=null ?
                    "По фото ≈ "+Math.round(ow/f.scale)+"×"+Math.round(oh/f.scale)+" мм":"";
                main.post(()->{
                    if(f.revision!=version)return;
                    f.bounds=r; f.modernCrop=true; f.hasDetail=false; f.cropped=ok; f.processed=true; f.measure=measure;
                    if(!f.listening) analyze(f);
                    else {if(!f.phase.startsWith("MiniMax"))f.phase="Диктовка"; f.save();}
                });
            } catch(Exception e){main.post(()->{if(version==f.revision){f.problem="Ошибка фото · пересними";f.save();}});}
        });
    }
    // Decode just the selected part at the original camera resolution. Do not
    // use the whitened preview to read fine print or persist the enlarged label.
    private static byte[] detail(File raw,int[] r){
        if(r==null || !Cutout.available)return null;
        BitmapRegionDecoder decoder=null;
        Bitmap section=null,zoom=null;
        try{
            decoder=BitmapRegionDecoder.newInstance(raw.getPath(),false);
            if(decoder==null)return null;
            section=decoder.decodeRegion(new Rect(r[0],r[1],r[2],r[3]),null);
            if(section==null)return null;
            int w=section.getWidth(),h=section.getHeight();
            int[] p=rgb(section);section.recycle();section=null;
            Cutout.Label label=Cutout.detail(p,w,h,new int[]{0,0,w,h});
            if(label==null)return null;
            zoom=Bitmap.createBitmap(label.pixels,label.width,label.height,Bitmap.Config.ARGB_8888);
            return jpeg(zoom,96);
        }catch(IOException|RuntimeException|LinkageError ignored){return null;}
        finally{
            if(section!=null)section.recycle();
            if(zoom!=null)zoom.recycle();
            if(decoder!=null)decoder.recycle();
        }
    }
    void analyze(Frame f) {
        int service=prefs.getInt("service",0),version=++f.revision;
        f.packed=false;f.ready=false;f.problem="";
        if(f.missedVoice && !f.voiceIssue.isEmpty()){
            f.problem="Голос · "+f.voiceIssue;f.save();return;
        }
        if(service==0) {
            if(!f.hint.isEmpty())f.name=Vision.clean(f.hint,90);
            f.ready=!f.name.isEmpty() && f.cropped;
            f.problem=f.ready?"":!f.voiceIssue.isEmpty()?f.voiceIssue:f.name.isEmpty()?"Нужно название":"Проверь границы";
            f.save();return;
        }
        f.phase="В очереди";f.save();
        String hint=f.hint;
        int[] bounds=f.bounds;
        boolean fullFrame=f.manual==null && f.cropped && prefs.getBoolean("fullFrame",false);
        network.execute(()->{
            if(version!=f.revision)return;
            main.post(()->{
                if(f.revision!=version)return;
                f.phase="Распознаю";refresh();
                main.postDelayed(()->{
                    if(version==f.revision && !f.ready && f.problem.isEmpty()){
                        f.revision++;f.problem="Слишком долго · повтори";f.save();
                    }
                },55000);
            });
            try {
                byte[] label=detail(f.raw(),bounds);
                byte[] original=fullFrame && f.raw().isFile()?Files.readAllBytes(f.raw().toPath()):null;
                if(version!=f.revision)return;
                JSONObject j=Vision.run(prefs,service,hint,Files.readAllBytes(f.photo().toPath()),label,original);
                main.post(()->{
                    if(version!=f.revision)return;
                    f.name=Vision.clean(j.optString("name"),90);
                    f.category=Vision.clean(j.optString("category",""),60);
                    f.notes=Vision.clean(Replies.parameters(j),200);
                    f.hasDetail=label!=null;
                    boolean unreadable=Replies.unclear(j);
                    f.qty=Math.min(100000,Math.max(1,j.optInt("qty",1)));
                    String kind=j.optString("kind");
                    f.kind=kind.equals("tool")&&f.qty==1?"tool":kind.equals("supply")?"supply":"item";
                    f.ready=!unreadable && f.cropped && !f.missedVoice && !f.name.isEmpty() && j.optBoolean("sure",false);
                    f.problem=f.ready?"":!f.voiceIssue.isEmpty()?f.voiceIssue:f.missedVoice?"Проверь диктовку":!f.cropped?"Проверь границы":
                        unreadable?"Не разобрал маркировку · проверь параметры":"Уточни название";
                    f.save();
                });
            }catch(Exception e){main.post(()->{
                if(f.revision==version){f.problem=Vision.problem(e);f.save();}
            });}
        });
    }
}
