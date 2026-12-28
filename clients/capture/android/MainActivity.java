package org.ducksidian.capture;

import android.Manifest;
import android.app.*;
import android.content.*;
import android.content.pm.PackageManager;
import android.graphics.*;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.*;

import android.text.*;
import android.view.*;
import android.widget.*;
import java.io.*;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.nio.file.Files;

public final class MainActivity extends Activity implements Lens.Listener {
    static final int BG=0xff121322,PANEL=0xff23253c,WHITE=0xfff8f8ff,GRAY=0xffb7bdd3,
        MINT=0xff84f1de,VIOLET=0xffc7b8ff,ORANGE=0xffffc38e;
    Library lib; SharedPreferences prefs;
    LinearLayout root;
    ListView rows;
    final ArrayList<Integer> visibleFrames=new ArrayList<>();
    final android.util.LruCache<String,Bitmap> icons=new android.util.LruCache<>(72);
    Lens lens;
    TextView info, feedback, roll, progress, review, mic, ref, destination;
    String page="",notice="";
    boolean filter,alive,busy=false;
    Voice recording;
    Dialog voiceDialog;
    Library.Frame spoken;
    Button shutter;
    int input=-1, lastShot;
    static final int RED=0xffff686e;
    boolean live(){return page.equals("camera") && recording!=null;}
    final Handler handler=new Handler(Looper.getMainLooper());
    File saving;
    int dp(int n){return Math.round(n*getResources().getDisplayMetrics().density);}
    GradientDrawable bg(int color,int r){
        GradientDrawable d=new GradientDrawable();d.setColor(color);d.setCornerRadius(dp(r));return d;
    }
    LinearLayout box(boolean horizontal){
        LinearLayout l=new LinearLayout(this);
        l.setOrientation(horizontal?LinearLayout.HORIZONTAL:LinearLayout.VERTICAL);
        l.setGravity(horizontal?Gravity.CENTER_VERTICAL:Gravity.START);
        return l;
    }
    <T extends View> T add(LinearLayout l,T v,int width,int height,float weight,int gap){
        LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(width,height,weight);
        if(l.getOrientation()==LinearLayout.HORIZONTAL)lp.leftMargin=dp(gap);
        else lp.topMargin=dp(gap);
        l.addView(v,lp);return v;
    }
    TextView text(String s,int size,int color,boolean bold){
        TextView t=new TextView(this);
        t.setText(s);t.setTextColor(color);t.setTextSize(size);t.setIncludeFontPadding(true);
        if(bold)t.setTypeface(Typeface.DEFAULT_BOLD);
        return t;
    }
    TextView line(LinearLayout l,String s,int size,int color,int gap){
        return add(l,text(s,size,color,size>=18),-1,-2,0,gap);
    }
    Button button(String s,int color,Runnable click){
        Button b=new Button(this);
        b.setAllCaps(false);b.setText(s);b.setTypeface(Typeface.DEFAULT_BOLD);b.setTextSize(15);
        b.setTextColor(color==PANEL?WHITE:BG);b.setBackground(bg(color,16));b.setStateListAnimator(null);
        b.setPadding(dp(6),0,dp(6),0);b.setMinWidth(0);b.setMinimumWidth(0);
        b.setOnClickListener(v->click.run());
        return b;
    }
    Button action(LinearLayout parent,String title,int c,Runnable click){
        return add(parent,button(title,c,click),-1,dp(52),0,10);
    }
    Button chip(LinearLayout l,String s,int c,Runnable click){
        return add(l,button(s,c,click),0,dp(48),1,l.getChildCount()==0?0:8);
    }
    LinearLayout bar(LinearLayout l,int gap){return add(l,box(true),-1,-2,0,gap);}
    EditText field(LinearLayout l,String label,String value,int max){
        line(l,label,14,GRAY,15);
        EditText e=new EditText(this);
        e.setSingleLine(true);e.setSaveEnabled(false);e.setTextColor(WHITE);e.setHintTextColor(GRAY);
        e.setBackground(bg(PANEL,12));e.setTextSize(16);e.setPadding(dp(12),0,dp(12),0);
        e.setFilters(new InputFilter[]{new InputFilter.LengthFilter(max)});e.setText(value);
        return add(l,e,-1,dp(50),0,5);
    }
    String value(EditText e){return e.getText().toString().trim();}
    Spinner selector(LinearLayout l,String[] labels,int choice){
        Spinner s=new Spinner(this);
        s.setAdapter(new ArrayAdapter<>(this,android.R.layout.simple_spinner_dropdown_item,labels));
        s.setSelection(choice);s.setBackground(bg(PANEL,12));
        return add(l,s,-1,dp(50),0,8);
    }
    LinearLayout scroll(){
        ScrollView s=add(root,new ScrollView(this),-1,0,1,6);
        LinearLayout l=box(false);l.setPadding(0,0,0,dp(20));s.addView(l);return l;
    }
    void screen(String id){
        release();
        if(lens!=null){lens.stop();lens=null;}
        page=id;
        root=box(false);root.setBackgroundColor(BG);
        root.setPadding(dp(16),dp(10),dp(16),dp(14));
        root.setOnApplyWindowInsetsListener((v,i)->{
            v.setPadding(dp(16)+i.getSystemWindowInsetLeft(),dp(10)+i.getSystemWindowInsetTop(),
                dp(16)+i.getSystemWindowInsetRight(),dp(14)+i.getSystemWindowInsetBottom());
            return i;
        });
        setContentView(root);root.requestApplyInsets();
        if(id.equals("camera"))getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        else getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }
    void title(String name,Runnable back){
        LinearLayout t=bar(root,0);
        add(t,button("‹",PANEL,back),dp(48),dp(48),0,0).setTextSize(27);
        add(t,text(name,23,WHITE,true),0,-2,1,12);
    }
    void toast(String msg){Toast.makeText(this,msg,Toast.LENGTH_SHORT).show();}
    void ask(String title,String message,String yes,Runnable action){
        new AlertDialog.Builder(this).setTitle(title).setMessage(message)
            .setPositiveButton(yes,(d,w)->action.run()).setNegativeButton("Отмена",null).show();
    }
    String target(){return prefs.getString("target","Б1");}
    boolean permission(String p){return checkSelfPermission(p)==PackageManager.PERMISSION_GRANTED;}
    public void onCreate(Bundle b){
        super.onCreate(b);
        lib=Library.get(this);prefs=lib.prefs;
        getWindow().setStatusBarColor(BG);getWindow().setNavigationBarColor(BG);
        if(Build.VERSION.SDK_INT>=30)getWindow().setDecorFitsSystemWindows(false);
        lib.notify=this::update;
        if(b!=null && b.getString("saving")!=null)saving=new File(b.getString("saving"));
        camera();
        lastShot=lib.frames.size();
        if(!permission(Manifest.permission.CAMERA))requestPermissions(new String[]{Manifest.permission.CAMERA},11);
    }
    protected void onSaveInstanceState(Bundle b){
        super.onSaveInstanceState(b);if(saving!=null)b.putString("saving",saving.getAbsolutePath());
    }
    public void onRequestPermissionsResult(int code,String[] p,int[] result){
        super.onRequestPermissionsResult(code,p,result);
        if(code==12){
            prefs.edit().putBoolean("asrEnabled",permission(Manifest.permission.RECORD_AUDIO)).apply();
            notice=voiceOn()?"MiniMax · зажми кнопку и назови предмет":"Нет разрешения на микрофон";
        }
        if(code==13)toast(permission(Manifest.permission.RECORD_AUDIO)?"Нажми «Проверить голос» ещё раз":"Разреши доступ к микрофону");
        if(code==11 && !permission(Manifest.permission.CAMERA))toast("Разреши камеру в настройках приложения");
        if(lens!=null && alive)lens.start();update();
    }
    protected void onResume(){super.onResume();alive=true;if(lens!=null)lens.start();update();}
    protected void onPause(){alive=false;if(voiceDialog!=null)voiceDialog.dismiss();if(lens!=null)lens.stop();cancelPress();super.onPause();}
    protected void onDestroy(){handler.removeCallbacksAndMessages(null);lib.notify=null;super.onDestroy();}
    public void onBackPressed(){
        if(page.equals("camera"))super.onBackPressed();
        else if(page.equals("edit")||page.equals("zip"))list();
        else camera();
    }
    boolean voiceOn(){
        return prefs.getBoolean("asrEnabled",false) && prefs.contains("sealed2") &&
            permission(Manifest.permission.RECORD_AUDIO);
    }
    void toggleVoice(){
        if(voiceOn()){
            release();prefs.edit().putBoolean("asrEnabled",false).apply();
            notice="Голос выключен";update();return;
        }
        if(!prefs.contains("sealed2")){
            ask("Нужен ключ MiniMax","В настройках выбери MiniMax, введи ключ и нажми «Сохранить». Затем включи «Голос».",
                "Настроить",this::settings);return;
        }
        Runnable enable=()->{
            prefs.edit().putBoolean("asrConsent",true).apply();
            if(!permission(Manifest.permission.RECORD_AUDIO)){
                requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO},12);return;
            }
            prefs.edit().putBoolean("asrEnabled",true).apply();
            notice="MiniMax · зажми кнопку, назови предмет и отпусти";update();
        };
        if(prefs.getBoolean("asrConsent",false))enable.run();
        else ask("Диктовка через MiniMax","После отпускания кнопки запись уйдёт в MiniMax ASR для расшифровки. "+
            "Нужен интернет, возможна плата за звук. При ошибке запись останется в карточке для повтора.",
            "Включить",enable);
    }
    void speechTest(String entered){
        if(entered.isEmpty()&&!prefs.contains("sealed2")){toast("Введи ключ MiniMax");return;}
        if(!permission(Manifest.permission.RECORD_AUDIO)){
            requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO},13);return;
        }
        LinearLayout l=box(false);l.setPadding(dp(20),dp(10),dp(20),dp(10));
        TextView message=line(l,"Зажми кнопку, скажи «свитч TP-Link» и отпусти. Аудио уйдёт в MiniMax. Запрос может быть платным.",16,WHITE,0);
        Button hold=action(l,"Зажми и говори",MINT,()->{});
        AlertDialog dialog=new AlertDialog.Builder(this).setTitle("Проверка MiniMax ASR").setView(l)
                .setNegativeButton("Закрыть",null).create();
        Voice[] sample=new Voice[1];
        java.util.concurrent.atomic.AtomicBoolean closed=new java.util.concurrent.atomic.AtomicBoolean();
        Runnable abort=()->{
            if(sample[0]!=null){
                Voice voice=sample[0];sample[0]=null;
                voice.discard();
            }
        };
        voiceDialog=dialog;
        dialog.setOnDismissListener(d->{voiceDialog=null;closed.set(true);abort.run();});
        dialog.show();
        hold.setOnTouchListener((v,e)->{
            int action=e.getActionMasked();
            if(action==MotionEvent.ACTION_DOWN && sample[0]==null && hold.isEnabled()){
                try{
                    sample[0]=new Voice(File.createTempFile("voice-",".pcm",getCacheDir()));
                    hold.setText("●  Говори · отпусти для проверки");hold.setBackground(bg(RED,16));
                }catch(Exception ex){message.setText("Микрофон недоступен");}
            }else if(action==MotionEvent.ACTION_CANCEL){
                abort.run();hold.setText("Зажми и говори");hold.setBackground(bg(MINT,16));
            }else if(action==MotionEvent.ACTION_UP && sample[0]!=null){
                Voice voice=sample[0];sample[0]=null;
                hold.setEnabled(false);hold.setText("Проверяю…");hold.setBackground(bg(MINT,16));
                voice.finish(prefs,entered,closed::get,(words,issue)->{
                    voice.pcm.delete();
                    if(closed.get())return;
                    message.setText(issue.isEmpty()?"✓  "+words:issue);
                    message.setTextColor(issue.isEmpty()?MINT:ORANGE);
                    hold.setText("Зажми и говори");hold.setEnabled(true);
                });
            }
            return true;
        });
    }
    void camera(){
        screen("camera");notice="";
        LinearLayout head=bar(root,0);
        add(head,text("Duck Capture",22,WHITE,true),0,-2,1,0);
        destination=add(head,button(target(),VIOLET,this::targetDialog),dp(68),dp(46),0,4);
        add(head,button("Настроить",PANEL,this::settings),dp(104),dp(46),0,8);
        info=line(root,"",14,GRAY,9);
        lens=add(root,new Lens(this,this),-1,0,1,10);
        feedback=line(root,"",15,MINT,8);feedback.setMaxLines(2);feedback.setMinLines(2);
        feedback.setGravity(Gravity.CENTER);
        LinearLayout options=bar(root,3);
        ref=chip(options,"Снять фон",PANEL,this::background);
        mic=chip(options,"Голос",PANEL,this::toggleVoice);
        LinearLayout bottom=bar(root,12);
        shutter=add(bottom,button("Снять",MINT,()->{press(999);release();}),0,dp(72),1.5f,0);
        shutter.setTextSize(18);
        shutter.setOnTouchListener((v,e)->{
            int action=e.getActionMasked();
            int id=e.getPointerId(e.getActionIndex());
            if(action==MotionEvent.ACTION_DOWN)press(id);
            if(action==MotionEvent.ACTION_CANCEL)cancelPress();
            else if((action==MotionEvent.ACTION_UP || action==MotionEvent.ACTION_POINTER_UP) && input==id)release();
            return true;
        });
        roll=add(bottom,button("Партия",PANEL,this::list),0,dp(72),1,10);
        update();
    }
    void targetDialog(){
        LinearLayout l=box(false);l.setPadding(dp(20),0,dp(20),0);
        EditText code=field(l,"Код на наклейке",target(),14);
        new AlertDialog.Builder(this).setTitle("Куда сложишь партию?").setView(l)
            .setPositiveButton("Применить",(d,w)->{
                String v=value(code).toUpperCase(Locale.ROOT);
                if(!v.matches("[А-ЯЁ]{1,2}[1-9][0-9]{0,6}(-[A-Z][0-9]{1,2})?")){
                    toast("Введи код кириллицей, например Б1");return;
                }
                prefs.edit().putString("target",v).apply();update();
            }).setNegativeButton("Отмена",null).show();
    }
    void press(int control){
        if(!alive || input!=-1 || lens==null)return;
        if(!permission(Manifest.permission.CAMERA)){
            requestPermissions(new String[]{Manifest.permission.CAMERA},11);return;
        }
        input=control;
        lens.capture(false);
    }
    void cancelPress(){
        input=-1;
        if(recording==null)return;
        recording.discard();recording=null;
        handler.removeCallbacks(pulse);
        notice="Запись прервана · фото осталось в партии";
        Library.Frame target=spoken;spoken=null;
        lib.voice(target,"",notice);
        update();
    }
    void release(){
        input=-1;
        Voice current=recording;
        if(current==null)return;
        current.stop();
        recording=null;
        Library.Frame target=spoken;spoken=null;
        int shot=lastShot;
        handler.removeCallbacks(pulse);
        notice="Кадр "+shot+" · распознаю речь. Снимай следующий";
        target.phase="MiniMax · распознаю речь";target.save();
        current.finish(prefs,"",()->target.deleted,(words,issue)->{
            if(target.deleted)return;
            lib.voice(target,words,issue);
            if(lastShot==shot && !isDestroyed() && !live() && page.equals("camera")){
                notice=issue.isEmpty()?"✓  "+words:issue;
                update();
            }
        });
        update();
    }
    private final Runnable pulse=new Runnable(){
        public void run(){if(live()){meter();handler.postDelayed(this,85);}}
    };
    void meter(){
        if(!live())return;
        long ms=SystemClock.elapsedRealtime()-recording.start;
        int bars=Math.min(10,(int)Math.sqrt(recording.peak/100.0));
        String level="▮▮▮▮▮▮▮▮▮▮".substring(0,bars)+"··········".substring(bars);
        shutter.setText("●  "+String.format(Locale.ROOT,"%02d:%02d",ms/60000,ms/1000%60)+"   Отпусти");
        feedback.setTextColor(ORANGE);
        feedback.setText(recording.failed?"Ошибка микрофона · отпусти кнопку":
            "●  Идёт запись   "+level+"\n"+(ms>1500 && bars==0?"Проверь уровень микрофона":"Говори, пока держишь кнопку"));
    }
    boolean isVolume(int code){return code==KeyEvent.KEYCODE_VOLUME_UP || code==KeyEvent.KEYCODE_VOLUME_DOWN;}
    public boolean onKeyDown(int code,KeyEvent e){
        if(page.equals("camera") && isVolume(code)){
            if(e.getRepeatCount()==0)press(1000+code);
            return true;
        }
        return super.onKeyDown(code,e);
    }
    public boolean onKeyUp(int code,KeyEvent e){
        if(isVolume(code) && input==1000+code){release();return true;}
        return super.onKeyUp(code,e);
    }
    public void onWindowFocusChanged(boolean focus){
        super.onWindowFocusChanged(focus);
        if(!focus && input!=-1)cancelPress();
    }
    public void status(String msg){notice=msg;update();}
    public void frame(byte[] data,int w,int h,int angle,boolean reference){
        if(reference){
            status("Сохраняю фон…");
            lib.reference(data,w,h,angle,()->{
                status("Фон снят · автообрезка включена");
                if(alive && page.equals("camera"))ask("Масштаб линейки","Автообрезка уже работает. Отметь 0 и 10 см на линейке для оценки размеров. Изображение можно увеличить.","Отметить",this::calibrate);
            });return;
        }
        boolean dictate=voiceOn();
        Library.Frame f=lib.shot(data,w,h,angle,dictate);
        Voice micNow=null;
        if(dictate)try{micNow=new Voice(f.audio());}catch(IOException|RuntimeException ignored){}
        lastShot=lib.frames.size();
        notice="Кадр "+lastShot+" · можно снимать дальше";
        if(micNow!=null){
            recording=micNow;spoken=f;
            shutter.setBackground(bg(RED,16));
            pulse.run();
        }else if(dictate){
            notice="Микрофон недоступен · проверь доступ";
            lib.voice(f,"",notice);
        }
        if(lens!=null){lens.setAlpha(.38f);lens.animate().alpha(1).setDuration(160);}
        update();
    }
    void background(){
        String[] actions=prefs.contains("background")?
            new String[]{"Снять пустой стол заново","Отметить 10 см на линейке","Забыть фон и масштаб"}:
            new String[]{"Снять пустой стол"};
        new AlertDialog.Builder(this).setTitle("Оставь линейку, убери вещи").setItems(actions,(d,i)->{
            if(i==0 && lens!=null)lens.capture(true);
            if(i==1)calibrate();
            if(i==2){prefs.edit().remove("background").remove("scale").apply();status("Фон сброшен");}
        }).show();
    }
    int[] counts(){
        int ready=0,problems=0,processing=0;
        for(Library.Frame f:lib.frames)if(!f.skip && !f.packed){
            if(f.ready)ready++;else if(!f.problem.isEmpty())problems++;else processing++;
        }
        return new int[]{ready,problems,processing};
    }
    void update(){
        if(page.equals("camera") && lens==null)return;
        int[] c=counts();
        String total=c[0]+" готовы   ·   "+c[2]+" в работе   ·   "+c[1]+" проверить";
        if(page.equals("camera")){
            info.setText(total);
            mic.setText(voiceOn()?"Голос  ● вкл":"Голос  ○ выкл");
            mic.setTextColor(voiceOn()?MINT:WHITE);
            destination.setText(target());
            ref.setText(prefs.contains("background")?(prefs.contains("scale")?"Фон и шкала ✓":"Фон снят ✓"):"Снять фон");
            roll.setText("Партия  ·  "+lib.frames.size());
            if(live()){meter();return;}
            feedback.setTextColor(MINT);
            shutter.setBackground(bg(MINT,16));
            shutter.setText(voiceOn()?"Зажми и говори":"●  Снять");
            feedback.setText(!lib.warning.isEmpty()?lib.warning:!notice.isEmpty()?notice:
                voiceOn()?"Зажми, скажи «свитч TP-Link» и отпусти":"Нажми «Голос» для диктовки через MiniMax.");
        }else if(page.equals("list") && rows!=null){
            progress.setText(total);
            destination.setText("Куда  ·  "+target());
            review.setText(filter?"Показать все":"Проверить · "+c[1]);
            visibleFrames.clear();
            for(int i=lib.frames.size()-1;i>=0;i--){
                Library.Frame f=lib.frames.get(i);
                if(filter && (f.ready || f.skip || f.problem.isEmpty()))continue;
                visibleFrames.add(i);
            }
            if(rows.getAdapter()!=null)((BaseAdapter)rows.getAdapter()).notifyDataSetChanged();
        }
    }
    class Roll extends BaseAdapter {
        public int getCount(){return Math.max(1,visibleFrames.size());}
        public long getItemId(int position){return position;}
        public Object getItem(int position){return visibleFrames.isEmpty()?null:visibleFrames.get(position);}
        public View getView(int position,View old,ViewGroup parent){
                if(visibleFrames.isEmpty())return text(filter?"Всё проверено":"Сними первый предмет.",17,GRAY,false);
                int i=visibleFrames.get(position);
                Library.Frame f=lib.frames.get(i);
                LinearLayout item=box(true);item.setBackground(bg(PANEL,16));
                item.setPadding(dp(9),dp(10),dp(10),dp(10));
                ImageView thumb=add(item,new ImageView(MainActivity.this),dp(64),dp(64),0,0);
                thumb.setScaleType(ImageView.ScaleType.FIT_CENTER);
                if(f.processed){
                    String key=f.id+"-"+f.revision;
                    Bitmap icon=icons.get(key);
                    if(icon==null){
                        icon=BitmapFactory.decodeFile(f.thumb().getPath());
                        if(icon!=null)icons.put(key,icon);
                    }
                    thumb.setImageBitmap(icon);
                }
                LinearLayout detail=add(item,box(false),0,-2,1,11);
                line(detail,(i+1)+"  "+f.label(),16,WHITE,0).setMaxLines(2);
                line(detail,f.status()+(f.ready && !f.skip?"  ·  "+f.qty+" шт.":""),14,
                    f.skip?GRAY:f.ready?MINT:f.problem.isEmpty()?VIOLET:ORANGE,4);
                Button discard=add(item,button("Удалить",BG,()->discard(f)),dp(77),dp(44),0,3);
                discard.setTextColor(ORANGE);discard.setTextSize(13);discard.setFocusable(false);
                item.setOnClickListener(v->{
                    if(f.listening || (!f.processed && f.problem.isEmpty()))toast(f.listening?"Распознаю речь":"Сохраняю фото");
                    else edit(f);
                });
                return item;
        }
    }
    void list(){
        screen("list");title("Партия",this::camera);
        progress=line(root,"",14,GRAY,12);
        LinearLayout tabs=bar(root,10);
        destination=chip(tabs,"",VIOLET,this::targetDialog);
        review=chip(tabs,"",PANEL,()->{filter=!filter;update();});
        rows=add(root,new ListView(this),-1,0,1,10);
        rows.setDivider(new android.graphics.drawable.ColorDrawable(BG));
        rows.setDividerHeight(dp(8));
        rows.setAdapter(new Roll());
        action(root,"Собрать ZIP  →",MINT,this::pack);
        LinearLayout foot=bar(root,8);
        chip(foot,"Мои ZIP",PANEL,()->archives(null));
        chip(foot,"Новая партия",PANEL,()->{
            if(busy || counts()[2]>0){toast("Дождись завершения обработки");return;}
            ask("Очистить список?","Сначала сверь число добавленных позиций в ответе бота. Кадры текущей партии будут удалены с телефона. Готовые ZIP останутся.","Начать заново",()->{
                List<Library.Frame> previous=new ArrayList<>(lib.frames);
                String old=lib.batch;
                lib.newBatch();filter=false;
                prefs.edit().remove("index"+old).apply();
                lib.disk.execute(()->{
                    for(Library.Frame f:previous){f.raw().delete();f.photo().delete();f.thumb().delete();f.meta().delete();f.audio().delete();}
                });
                camera();
            });
        });
        update();
    }
    void discard(Library.Frame f){
        if(busy){toast("Дождись завершения упаковки");return;}
        ask("Удалить кадр "+(lib.frames.indexOf(f)+1)+"?",f.label()+
            "\nИз текущей партии удалятся фото и карточка. Готовые ZIP и учёт в боте сохранятся.","Удалить",()->{
                lib.delete(f);icons.evictAll();
                if(page.equals("edit"))list();
            });
    }
    void edit(Library.Frame f){
        screen("edit");
        title("Кадр "+(lib.frames.indexOf(f)+1),this::list);
        add((LinearLayout)root.getChildAt(0),button("Удалить",PANEL,()->discard(f)),dp(92),dp(46),0,6).setTextColor(ORANGE);
        LinearLayout l=scroll();
        ImageView pic=add(l,new ImageView(this),-1,dp(195),0,4);
        pic.setScaleType(ImageView.ScaleType.FIT_CENTER);pic.setBackground(bg(PANEL,15));
        pic.setImageBitmap(BitmapFactory.decodeFile((f.processed?f.photo():f.raw()).getPath()));
        if(f.processed){
            String explanation=f.manual!=null?"Границы заданы вручную":!f.cropped?"Весь кадр · проверь фон и границы":
                f.background.isEmpty()?"Автообрезка · по центру кадра":"Автообрезка · по фону и центру";
            TextView preview=line(l,explanation+" · нажми на фото для сравнения",14,MINT,6);
            pic.setOnClickListener(v->{
                boolean raw=pic.getTag()==null;
                Bitmap image=BitmapFactory.decodeFile((raw?f.raw():f.photo()).getPath());
                if(image==null){toast("Нет исходного кадра");return;}
                if(raw && f.bounds!=null){
                    Bitmap annotated=image.copy(Bitmap.Config.ARGB_8888,true);image.recycle();image=annotated;
                    Paint p=new Paint();p.setStyle(Paint.Style.STROKE);p.setColor(MINT);p.setStrokeWidth(Math.max(4,image.getWidth()/120));
                    new Canvas(image).drawRect(f.bounds[0],f.bounds[1],f.bounds[2],f.bounds[3],p);
                }
                pic.setTag(raw?Boolean.TRUE:null);pic.setImageBitmap(image);
                preview.setText(raw?"Исходник · нажми для возврата":explanation+" · нажми для сравнения");
            });
        }
        if(!f.modernCrop && f.manual==null && f.raw().isFile())
            line(l,"Кадр из прошлой версии. «Автообрезка по центру» пересчитает границы и размер по исходнику.",14,ORANGE,6);
        if(f.hasDetail)line(l,"Модель получила увеличенный фрагмент с мелкими деталями.",14,GRAY,6);
        if(!f.notes.isEmpty())line(l,f.notes,15,WHITE,6);
        line(l,f.status()+(f.measure.isEmpty()?"":"   ·   "+f.measure),15,f.ready?MINT:ORANGE,10);
        LinearLayout tools=bar(l,8);
        chip(tools,"Рамка вручную",PANEL,()->chooseBounds(f));
        chip(tools,"Без обрезки",PANEL,()->{
            BitmapFactory.Options opts=new BitmapFactory.Options();opts.inJustDecodeBounds=true;
            BitmapFactory.decodeFile(f.raw().getPath(),opts);
            if(opts.outWidth<=0){toast("Нужен новый кадр");return;}
            f.manual=new int[]{0,0,opts.outWidth,opts.outHeight};
            f.skip=false;lib.process(f);list();
        });
        String currentBg=prefs.getString("background","");
        action(l,"Автообрезка по центру",PANEL,()->{
            f.manual=null;f.skip=false;f.clean=prefs.getBoolean("clean",true);
            if(!currentBg.isEmpty() && currentBg.equals(f.background))f.scale=prefs.getFloat("scale",0);
            lib.process(f);list();
        });
        if(!currentBg.isEmpty() && !currentBg.equals(f.background)){
            action(l,"Применить новый фон",PANEL,()->ask("Сравнить с текущим фоном?",
                "Подходит, если телефон и линейка остались на месте. Обновлю обрезку и повторю анализ кадра.","Применить",()->{
                    f.background=currentBg;f.scale=prefs.getFloat("scale",0);
                    f.clean=prefs.getBoolean("clean",true);f.manual=null;f.skip=false;
                    lib.process(f);list();
                }));
        }
        if(f.audio().isFile()){
            line(l,"Запись сохранена на телефоне. Повтор отправит её в MiniMax ASR.",14,GRAY,10);
            action(l,"Повторить расшифровку",MINT,()->{
                if(!prefs.contains("sealed2")){toast("Сначала сохрани ключ MiniMax");return;}
                lib.retrySpeech(f);list();
            });
        }
        EditText hint=field(l,"Диктовка или уточнение для модели",f.hint,180);
        hint.setHint("Например, свитч TP-Link на 8 портов");
        int selected=prefs.getInt("service",0);
        if(selected==0)line(l,"Для анализа фото включи модель в настройках камеры.",14,GRAY,6);
        else line(l,"Модель · "+prefs.getString("model"+selected,Vision.DEFAULTS[selected]),14,GRAY,6);
        action(l,selected==0?"Применить подсказку":"Распознать заново",VIOLET,()->{
            f.voiceIssue="";f.forgetAudio();
            f.hint=value(hint);f.skip=false;f.missedVoice=false;
            if(f.processed && (f.modernCrop || f.manual!=null || !f.raw().isFile()))lib.analyze(f);else lib.process(f);
            list();
        });
        EditText name=field(l,"Название",f.name.isEmpty()?f.hint:f.name,90);
        EditText category=field(l,"Группа",f.category,60);
        line(l,"Тип учёта",14,GRAY,14);
        Spinner kind=selector(l,new String[]{"Предмет","Инструмент","Расходник"},
            f.kind.equals("tool")?1:f.kind.equals("supply")?2:0);
        EditText qty=field(l,"Количество",String.valueOf(f.qty),6);qty.setInputType(InputType.TYPE_CLASS_NUMBER);
        EditText notes=field(l,"Модель, параметры и примечание",f.notes,200);
        action(l,"Сохранить и принять",MINT,()->{
            if(!f.processed){toast("Сначала восстанови или пересними фото");return;}
            int q;
            try{q=Integer.parseInt(value(qty));}catch(Exception e){q=0;}
            int k=kind.getSelectedItemPosition();
            if(q<1 || q>100000 || (k==1 && q!=1)){toast("Проверь количество. Инструменты учитываются по одному.");return;}
            String title=Vision.clean(value(name),90);
            if(title.isEmpty()){name.setError("Укажи название");return;}
            f.revision++;f.name=title;f.qty=q;f.category=Vision.clean(value(category),60);
            f.kind=new String[]{"item","tool","supply"}[k];f.notes=Vision.clean(value(notes),200);
            f.voiceIssue="";f.forgetAudio();
            f.hint=value(hint);f.ready=true;f.skip=false;f.packed=false;f.missedVoice=false;f.problem="";f.save();list();
        });
        action(l,f.skip?"Вернуть в партию":"Пропустить этот кадр",PANEL,()->{
            f.skip=!f.skip;f.save();list();
        });
    }
    interface Points{void use(int x,int y,int x2,int y2);}
    void mark(File file,boolean ruler,int[] suggestion,Points result){
        Bitmap b=BitmapFactory.decodeFile(file.getPath());
        if(b==null){toast("Нет исходного кадра");return;}
        Dialog dlg=new Dialog(this,android.R.style.Theme_Material_NoActionBar_Fullscreen);
        LinearLayout layout=box(false);layout.setBackgroundColor(BG);
        layout.setPadding(dp(13),dp(32),dp(13),dp(36));
        line(layout,ruler?"Линейка  ·  10 см":"Границы предмета",19,WHITE,0);
        line(layout,"Два пальца меняют масштаб. Одним двигай фото или перетащи метку.",14,GRAY,5);
        TextView step=line(layout,"",15,MINT,8);
        PointView view=new PointView(this,b,ruler,suggestion);
        add(layout,view,-1,0,1,8);
        LinearLayout zoom=bar(layout,9);
        chip(zoom,"−",PANEL,()->view.zoom(.5f)).setTextSize(23);
        chip(zoom,"Весь кадр",PANEL,view::reset);
        chip(zoom,"+",PANEL,()->view.zoom(2f)).setTextSize(22);
        chip(zoom,"Назад",PANEL,view::undo);
        LinearLayout actions=bar(layout,9);
        chip(actions,"Отмена",PANEL,dlg::dismiss);
        Button done=chip(actions,ruler?"Применить":"Обрезать",MINT,()->{
            if(!view.valid())return;
            dlg.dismiss();result.use(view.x(0),view.y(0),view.x(1),view.y(1));
        });
        view.onChange(()->{
            done.setEnabled(view.valid());done.setAlpha(view.valid()?1f:.46f);
            String prompt=view.count==0?(ruler?"1 из 2 · коснись нуля на линейке":"1 из 2 · коснись первого угла"):
                view.count==1?(ruler?"2 из 2 · коснись отметки 10 см":"2 из 2 · коснись противоположного угла"):
                !view.valid()?"Раздвинь метки подальше":
                ruler?"10 см  ·  "+Math.round(Math.hypot(view.x(1)-view.x(0),view.y(1)-view.y(0)))+" пикс.  ·  проверь метки":"Рамка готова · проверь границы";
            step.setText(prompt);
        });
        dlg.setContentView(layout);dlg.show();
        dlg.getWindow().setLayout(-1,-1);
    }
    void calibrate(){
        mark(new File(lib.base,prefs.getString("background","")),true,null,(x,y,x2,y2)->{
            float distance=(float)Math.hypot(x-x2,y-y2);
            if(distance<40){toast("Слишком близко. Повтори разметку.");return;}
            prefs.edit().putFloat("scale",distance/100).apply();status("Готово · размеры в плоскости стола");
        });
    }
    void chooseBounds(Library.Frame f){
        mark(f.raw(),false,f.bounds,(x,y,x2,y2)->{
            if(Math.abs(x-x2)<24 || Math.abs(y-y2)<24){toast("Выбери рамку побольше");return;}
            f.manual=new int[]{Math.min(x,x2),Math.min(y,y2),Math.max(x,x2),Math.max(y,y2)};
            f.skip=false;lib.process(f);list();
        });
    }

    void settings(){
        screen("settings");title("Настройки",this::camera);
        LinearLayout l=scroll();
        line(l,"Распознавание",19,WHITE,6);
        line(l,"Выбранный провайдер получит фото и подсказку. Если предмет не выделен, уйдёт весь кадр. Запросы могут быть платными. Ключ остаётся на телефоне и в ZIP не попадает.",14,GRAY,5);
        Spinner providers=selector(l,Vision.SERVICES,prefs.getInt("service",0));
        LinearLayout api=add(l,box(false),-1,-2,0,0);
        EditText token=field(api,"Ключ API","",500);
        token.setInputType(InputType.TYPE_CLASS_TEXT|InputType.TYPE_TEXT_VARIATION_PASSWORD);
        token.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO);
        EditText model=field(api,"Модель · можно ввести вручную","",90);
        LinearLayout qwen=add(api,box(false),-1,-2,0,0);
        EditText domain=field(qwen,"Домен Qwen · Сингапур по умолчанию",prefs.getString("domain",""),110);
        domain.setHint("dashscope-intl.aliyuncs.com");
        line(qwen,"Для регионального ключа укажи домен рабочего пространства Model Studio.",13,GRAY,8);
        LinearLayout catalog=add(api,box(false),-1,-2,0,0);
        ArrayList<String> ids=new ArrayList<>(java.util.Arrays.asList(Replies.MINIMAX));
        String extra=prefs.getString("mmCatalog","");
        for(String id:extra.split(","))if(!id.isEmpty()&&!ids.contains(id))ids.add(id);
        LinearLayout picker=bar(catalog,10);
        chip(picker,"Модели  ▾",VIOLET,()->{
            ArrayList<String> shown=new ArrayList<>(ids);
            android.widget.ListPopupWindow menu=new android.widget.ListPopupWindow(this);
            menu.setAnchorView(picker);menu.setWidth(picker.getWidth());
            menu.setModal(true);menu.setHeight(Math.min(dp(54)*shown.size(),dp(265)));
            menu.setAdapter(new ArrayAdapter<>(this,android.R.layout.simple_list_item_1,shown));
            menu.setOnItemClickListener((parent,v,pos,id)->{
                model.setText(shown.get(pos));menu.dismiss();
            });
            menu.show();
        });
        Button reload=chip(picker,"Обновить список",PANEL,()->{});
        String catalogHint="Выбери модель выше или введи её имя. «Обновить список» запросит каталог MiniMax по ключу.";
        TextView catalogInfo=line(catalog,catalogHint,13,GRAY,5);
        action(catalog,"Проверить голос",PANEL,()->speechTest(value(token)));
        TextView testStatus=line(api,"Проверка отправит тестовую картинку с цифрами. Возможна плата за один запрос.",14,GRAY,10);
        Button test=action(api,"Проверить ключ и модель",MINT,()->{});
        TextWatcher reset=new TextWatcher(){
            public void beforeTextChanged(CharSequence t,int a,int b,int c){}
            public void onTextChanged(CharSequence t,int a,int b,int c){}
            public void afterTextChanged(Editable e){
                testStatus.setText("Проверка отправит тестовую картинку с цифрами. Возможна плата за один запрос.");
                testStatus.setTextColor(GRAY);
            }
        };
        token.addTextChangedListener(reset);model.addTextChangedListener(reset);domain.addTextChangedListener(reset);
        reload.setOnClickListener(v->{
            String entered=value(token);
            reload.setEnabled(false);catalogInfo.setText("Загружаю список…");
            lib.network.execute(()->{
                try{
                    List<String> available=Vision.models(prefs,entered);
                    handler.post(()->{
                        reload.setEnabled(true);
                        if(isDestroyed() || !page.equals("settings") || providers.getSelectedItemPosition()!=2 ||
                           !entered.equals(value(token))){catalogInfo.setText(catalogHint);return;}
                        ids.clear();ids.addAll(available);
                        for(String fallback:Replies.MINIMAX)if(!ids.contains(fallback))ids.add(fallback);
                        prefs.edit().putString("mmCatalog",String.join(",",available)).apply();
                        catalogInfo.setText("Получено от API · "+available.size()+". Проверь поддержку фото.");
                    });
                }catch(Exception e){
                    handler.post(()->{
                        reload.setEnabled(true);
                        catalogInfo.setText(entered.equals(value(token))?"Каталог недоступен. "+Vision.problem(e)+
                            ". Можно выбрать из списка или ввести имя.":catalogHint);
                    });
                }
            });
        });
        test.setOnClickListener(v->{
            int id=providers.getSelectedItemPosition();
            String entered=value(token),region=value(domain),raw=value(model);
            String choice=raw.isEmpty()?Vision.DEFAULTS[id]:raw;
            if(entered.isEmpty()&&!prefs.contains("sealed"+id)){token.setError("Нужен ключ");return;}
            if(id==1)try{Vision.endpoint(1,region);}catch(IOException e){domain.setError(e.getMessage());return;}
            test.setEnabled(false);test.setText("Проверяю…");testStatus.setTextColor(GRAY);
            testStatus.setText("Проверяю "+choice+" на служебной картинке…");
            lib.network.execute(()->{
                String message;
                try{message=Vision.test(prefs,id,region,choice,entered);}
                catch(Exception e){message=Vision.problem(e);}
                String result=message;
                handler.post(()->{
                    test.setEnabled(true);test.setText("Проверить ключ и модель");
                    if(isDestroyed() || !page.equals("settings") || id!=providers.getSelectedItemPosition() ||
                       !entered.equals(value(token)) || !raw.equals(value(model)) || !region.equals(value(domain)))return;
                    testStatus.setText(result+(result.startsWith("✓")?" Нажми «Сохранить».":""));
                    testStatus.setTextColor(result.startsWith("✓")?MINT:ORANGE);
                });
            });
        });
        action(api,"Удалить ключ с телефона",PANEL,()->{
            int id=providers.getSelectedItemPosition();
            prefs.edit().remove("sealed"+id).apply();
            if(id==2){
                prefs.edit().remove("mmCatalog").remove("asrEnabled").remove("asrConsent").apply();
                ids.clear();java.util.Collections.addAll(ids,Replies.MINIMAX);
                catalogInfo.setText(catalogHint);
            }
            token.setText("");token.setHint("Введи ключ");toast("Ключ удалён");
        });
        providers.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener(){
            public void onNothingSelected(AdapterView<?> a){}
            public void onItemSelected(AdapterView<?> a,View v,int pos,long id){
                api.setVisibility(pos==0?View.GONE:View.VISIBLE);
                qwen.setVisibility(pos==1?View.VISIBLE:View.GONE);
                catalog.setVisibility(pos==2?View.VISIBLE:View.GONE);
                model.setText(prefs.getString("model"+pos,Vision.DEFAULTS[pos]));
                token.setText("");token.setHint(prefs.contains("sealed"+pos)?"Уже сохранён":"Введи ключ");
            }
        });
        CheckBox fullFrame=add(api,new CheckBox(this),-1,-2,0,14);
        fullFrame.setText("Сверять автообрезку с полным кадром");fullFrame.setTextColor(WHITE);
        fullFrame.setChecked(prefs.getBoolean("fullFrame",false));
        line(api,"Мелкие надписи отправляются крупным планом, если найдены. Для сверки уйдёт также исходник со всем столом. Ручная рамка ограничивает отправку. Дополнительные изображения могут увеличить стоимость.",13,GRAY,4);
        CheckBox clean=add(l,new CheckBox(this),-1,-2,0,18);
        clean.setText("Осветлять фон внутри обрезанного фото");clean.setTextColor(WHITE);
        clean.setChecked(prefs.getBoolean("clean",true));
        line(l,"Автообрезка работает и без осветления. Сними пустой стол, затем клади предмет в центр. В карточке нажми на фото, чтобы увидеть исходник и рамку.",14,GRAY,4);
        line(l,"Голос",19,WHITE,16);
        line(l,"Голос работает через MiniMax ASR. Сохрани ключ MiniMax и включи «Голос» у камеры. Запись после отпускания кнопки уходит в MiniMax. Нужен интернет, возможна отдельная плата. Для фото можно выбрать другой сервис.",14,GRAY,4);
        line(l,"Подсказка для штатива",19,WHITE,14);
        line(l,"Кнопки громкости делают кадр. Не двигай телефон и линейку после съёмки фона. Новый ракурс требует нового образца.",14,GRAY,4);
        action(l,"Сохранить",MINT,()->{
            int id=providers.getSelectedItemPosition();
            try {
                SharedPreferences.Editor changes=prefs.edit().putInt("service",id).putBoolean("clean",clean.isChecked());
                if(id>0){
                    if(id==1){
                        Vision.endpoint(id,value(domain));
                        changes.putString("domain",value(domain));
                    }
                    if(!value(token).isEmpty())Vision.save(prefs,id,value(token));
                    if(!prefs.contains("sealed"+id)){token.setError("Нужен ключ");return;}
                    changes.putBoolean("fullFrame",fullFrame.isChecked());
                    changes.putString("model"+id,value(model).isEmpty()?Vision.DEFAULTS[id]:value(model));
                }
                changes.apply();camera();
            }catch(IOException e){toast("Проверь домен Qwen");}
            catch(Exception e){toast("Не удалось сохранить ключ в Android Keystore");}
        });
    }
    void pack(){
        if(busy){toast("Архив собирается");return;}
        int[] counts=counts();
        if(counts[0]==0){toast("Нет новых готовых кадров. Предыдущие файлы в «Мои ZIP».");return;}
        if(counts[1]+counts[2]>0){
            ask("Отправить только готовые?","Будет упаковано "+counts[0]+". В работе или требуют проверки "+(counts[1]+counts[2])+". Они останутся в списке.","Только готовые",this::makePack);
        }else makePack();
    }
    void makePack(){
        List<Pack.Entry> entries=new ArrayList<>();
        List<Library.Frame> selected=new ArrayList<>();
        String to=target();
        try{
            for(Library.Frame f:lib.frames)if(f.ready && !f.skip && !f.packed){
                entries.add(new Pack.Entry(f.id,f.row().toString(),f.photo()));
                selected.add(f);
            }
        }catch(Exception e){toast("Проверь поля");return;}
        busy=true;
        screen("zip");title("Упаковка",this::list);
        line(root,"Сохраняю фото и список в ZIP…",17,MINT,20);
        lib.photos.execute(()->{
            try{
                List<File> parts=Pack.write(lib.exports,to,entries);
                handler.post(()->{
                    busy=false;
                    for(Library.Frame f:selected){f.packed=true;f.save();}
                    if(alive && page.equals("zip"))archives(parts);
                    else toast("Готово · смотри «Мои ZIP»");
                });
            }catch(Exception e){handler.post(()->{busy=false;toast("Ошибка ZIP · проверь фото и место на телефоне");list();});}
        });
    }
    void archives(List<File> parts){
        screen("zip");title(parts==null?"Мои ZIP":"Партия для "+target(),this::list);
        LinearLayout l=scroll();
        line(l,"Когда вещи уже на месте, отправь все ZIP файлами в тему «Мастерская». Бот сразу добавит их по адресу, который был выбран при сборке. Если Telegram не даёт выбрать тему, сохрани ZIP и прикрепи его из чата.",15,GRAY,9);
        if(parts==null){
            File[] files=lib.exports.listFiles((d,n)->n.endsWith(".zip"));
            parts=files==null?new ArrayList<>():new ArrayList<>(java.util.Arrays.asList(files));
            parts.sort((a,b)->Long.compare(b.lastModified(),a.lastModified()));
        }
        if(parts.isEmpty())line(l,"Здесь будут собранные партии",16,GRAY,22);
        for(File f:parts){
            line(l,f.getName(),17,WHITE,24);
            String date=android.text.format.DateFormat.format("dd.MM · HH:mm",f.lastModified()).toString();
            line(l,date+"   ·   "+String.format(Locale.ROOT,"%.2f МБ",f.length()/1e6),14,GRAY,3);
            LinearLayout b=bar(l,10);
            chip(b,"Поделиться",MINT,()->{
                Uri u=Exports.uri(f);
                Intent intent=new Intent(Intent.ACTION_SEND).setType("application/zip")
                    .putExtra(Intent.EXTRA_STREAM,u).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
                intent.setClipData(ClipData.newRawUri("Duck Capture",u));
                startActivity(Intent.createChooser(intent,"Отправить ZIP в Telegram"));
            });
            chip(b,"Сохранить",PANEL,()->{
                saving=f;
                startActivityForResult(new Intent(Intent.ACTION_CREATE_DOCUMENT).setType("application/zip")
                    .addCategory(Intent.CATEGORY_OPENABLE).putExtra(Intent.EXTRA_TITLE,f.getName()),90);
            });
            add(b,button("×",PANEL,()->ask("Удалить ZIP?","Удалится только эта копия в приложении.","Удалить",()->{
                if(!f.delete())toast("Не удалось удалить файл");archives(null);
            })),dp(42),dp(48),0,8);
        }
    }
    protected void onActivityResult(int request,int result,Intent data){
        super.onActivityResult(request,result,data);
        if(request==90 && result==RESULT_OK && data!=null && data.getData()!=null && saving!=null){
            File file=saving;saving=null;
            lib.disk.execute(()->{
                try(OutputStream out=getContentResolver().openOutputStream(data.getData())){
                    if(out==null)throw new IOException();
                    Files.copy(file.toPath(),out);
                    handler.post(()->toast("ZIP сохранён"));
                }catch(Exception e){handler.post(()->toast("Не удалось сохранить ZIP"));}
            });
        }
    }
}
