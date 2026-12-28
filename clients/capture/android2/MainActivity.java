package org.ducksidian.capture2;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.ColorDrawable;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.SystemClock;
import android.os.VibrationEffect;
import android.os.Vibrator;
import android.text.InputFilter;
import android.text.InputType;
import android.text.TextUtils;
import android.util.LruCache;
import android.view.Gravity;
import android.view.HapticFeedbackConstants;
import android.view.KeyEvent;
import android.view.MotionEvent;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.widget.BaseAdapter;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.HorizontalScrollView;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ListView;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;
import org.json.JSONArray;
import org.json.JSONObject;
import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** One big button. Everything else is optional. */
public final class MainActivity extends Activity implements Lens.Listener, Sync.News {
    private static final int BG = 0xff121322, PANEL = 0xff23253c, WHITE = 0xfff8f8ff, GRAY = 0xffb7bdd3,
        MINT = 0xff84f1de, VIOLET = 0xffc7b8ff, ORANGE = 0xffffc38e, RED = 0xffff686e;
    private static final Pattern PAIR = Pattern.compile("duck2:([0-9.]{7,15}):([0-9]{2,5}):([A-Za-z0-9_-]{43}):([A-Za-z0-9_-]{16,64})");
    private static final String BOT = "https://t.me/DuckSidian_bot?start=capture";

    private enum Page {CONNECT, CAMERA, LIST, EDIT, PLACES, SETTINGS}

    private interface Pick {
        void use(String target);
    }

    private static Sync sync;
    private static Speaker speaker;
    private Store store;
    private Page page;
    private Runnable back;
    private LinearLayout root;

    // Camera page.
    private Lens lens;
    private Button target, shutter, roll, single, spread;
    private TextView info;
    private LinearLayout result;
    private String notice = "", drawn = "", last = "";
    private Voice voice;
    private Shot spoken;
    private int held = -1;
    private boolean resumed, starting;
    private String silent = "";

    // List page.
    private final List<Object[]> entries = new ArrayList<>();
    private ListView rows;
    private Button filter;
    private boolean onlyDoubts;
    private final LruCache<String, Bitmap> thumbs = new LruCache<>(80);
    private final ExecutorService painter = Executors.newSingleThreadExecutor();
    private String tried = "";

    // ---- small building blocks

    private int dp(int n) {
        return Math.round(n * getResources().getDisplayMetrics().density);
    }

    private GradientDrawable shape(int color, int radius) {
        GradientDrawable drawable = new GradientDrawable();
        drawable.setColor(color);
        drawable.setCornerRadius(dp(radius));
        return drawable;
    }

    private LinearLayout box(boolean horizontal) {
        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(horizontal ? LinearLayout.HORIZONTAL : LinearLayout.VERTICAL);
        layout.setGravity(horizontal ? Gravity.CENTER_VERTICAL : Gravity.START);
        return layout;
    }

    private <T extends View> T add(LinearLayout parent, T view, int width, int height, float weight, int gap) {
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(width, height, weight);
        if (parent.getOrientation() == LinearLayout.HORIZONTAL) params.leftMargin = dp(gap);
        else params.topMargin = dp(gap);
        parent.addView(view, params);
        return view;
    }

    private LinearLayout row(LinearLayout parent, int gap) {
        return add(parent, box(true), -1, -2, 0, gap);
    }

    private TextView line(LinearLayout parent, String text, int size, int color, int gap) {
        TextView view = new TextView(this);
        view.setText(text);
        view.setTextSize(size);
        view.setTextColor(color);
        if (size >= 18) view.setTypeface(Typeface.DEFAULT_BOLD);
        return add(parent, view, -1, -2, 0, gap);
    }

    private Button button(String text, int color, Runnable click) {
        Button view = new Button(this);
        view.setAllCaps(false);
        view.setText(text);
        view.setTextSize(15);
        view.setTypeface(Typeface.DEFAULT_BOLD);
        view.setStateListAnimator(null);
        view.setPadding(dp(8), 0, dp(8), 0);
        view.setMinWidth(0);
        view.setMinimumWidth(0);
        paint(view, color);
        view.setOnClickListener(v -> click.run());
        return view;
    }

    private void paint(Button view, int color) {
        view.setTextColor(color == PANEL ? WHITE : BG);
        view.setBackground(shape(color, 16));
    }

    private Button wide(LinearLayout parent, String text, int color, Runnable click) {
        return add(parent, button(text, color, click), -1, dp(54), 0, 10);
    }

    private Button chip(LinearLayout parent, String text, int color, Runnable click) {
        return add(parent, button(text, color, click), 0, dp(48), 1, parent.getChildCount() == 0 ? 0 : 8);
    }

    private EditText field(LinearLayout parent, String label, String value, int max) {
        line(parent, label, 14, GRAY, 14);
        EditText view = new EditText(this);
        view.setTextSize(17);
        view.setTextColor(WHITE);
        view.setHintTextColor(GRAY);
        view.setSingleLine(true);
        view.setBackground(shape(PANEL, 12));
        view.setPadding(dp(12), 0, dp(12), 0);
        view.setFilters(new InputFilter[]{new InputFilter.LengthFilter(max)});
        view.setText(value);
        return add(parent, view, -1, dp(52), 0, 5);
    }

    private LinearLayout scroll() {
        ScrollView view = add(root, new ScrollView(this), -1, 0, 1, 6);
        LinearLayout content = box(false);
        content.setPadding(0, 0, 0, dp(24));
        view.addView(content);
        return content;
    }

    private void toast(String text) {
        Toast.makeText(this, text, Toast.LENGTH_LONG).show();
    }

    private void screen(Page next, Runnable onBack) {
        release();
        if (lens != null) {
            lens.stop();
            lens = null;
        }
        page = next;
        back = onBack;
        root = box(false);
        root.setBackgroundColor(BG);
        root.setOnApplyWindowInsetsListener((view, insets) -> {
            view.setPadding(dp(14) + insets.getSystemWindowInsetLeft(), dp(8) + insets.getSystemWindowInsetTop(),
                dp(14) + insets.getSystemWindowInsetRight(), dp(12) + insets.getSystemWindowInsetBottom());
            return insets;
        });
        setContentView(root);
        root.requestApplyInsets();
        if (next == Page.CAMERA) getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        else getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }

    private void title(String text) {
        LinearLayout head = row(root, 0);
        add(head, button("‹", PANEL, () -> back.run()), dp(50), dp(50), 0, 0).setTextSize(27);
        TextView view = line(head, text, 22, WHITE, 0);
        view.setLayoutParams(new LinearLayout.LayoutParams(0, -2, 1));
        view.setPadding(dp(12), 0, 0, 0);
        view.setMaxLines(1);
        view.setEllipsize(TextUtils.TruncateAt.END);
    }

    private boolean permission(String name) {
        return checkSelfPermission(name) == PackageManager.PERMISSION_GRANTED;
    }

    // ---- lifecycle

    @Override
    public void onCreate(Bundle state) {
        super.onCreate(state);
        store = Store.get(this);
        Link.init(getApplicationContext());
        if (sync == null) sync = new Sync(store);
        if (speaker == null) speaker = new Speaker(this);
        sync.news = this;
        store.changed = this::render;
        getWindow().setStatusBarColor(BG);
        getWindow().setNavigationBarColor(BG);
        if (Build.VERSION.SDK_INT >= 30) getWindow().setDecorFitsSystemWindows(false);
        if (store.paired()) camera();
        else connect();
        if (!permission(Manifest.permission.CAMERA)) {
            requestPermissions(new String[]{Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO}, 1);
        }
    }

    @Override
    public void onRequestPermissionsResult(int code, String[] names, int[] results) {
        super.onRequestPermissionsResult(code, names, results);
        if (lens != null && resumed) lens.start();
        render();
    }

    @Override
    protected void onResume() {
        super.onResume();
        resumed = sync.visible = true;
        if (lens != null) lens.start();
        sync.hurry();
        render();
    }

    @Override
    protected void onPause() {
        resumed = sync.visible = false;
        release();
        speaker.quiet();
        if (lens != null) lens.stop();
        super.onPause();
    }

    @Override
    protected void onDestroy() {
        if (sync.news == this) {
            sync.news = null;
            store.changed = null;
        }
        painter.shutdownNow();
        super.onDestroy();
    }

    @Override
    public void onWindowFocusChanged(boolean focus) {
        super.onWindowFocusChanged(focus);
        if (!focus) release();
        else if (page == Page.CONNECT || !sync.trouble.isEmpty()) fromClipboard(false);
    }

    @Override
    public void onBackPressed() {
        if (back != null) back.run();
        else super.onBackPressed();
    }

    // ---- connection

    private void connect() {
        screen(Page.CONNECT, null);
        LinearLayout page = scroll();
        line(page, "🦆 Duck Capture 2", 26, WHITE, 30);
        line(page, "Подключим телефон к мастерской. Один раз, секунд двадцать.", 17, GRAY, 10);
        line(page, "1.  Открой бота. Он пришлёт код подключения.", 17, WHITE, 26);
        line(page, "2.  Нажми под сообщением «Скопировать код».", 17, WHITE, 10);
        line(page, "3.  Вернись сюда. Дальше всё само.", 17, WHITE, 10);
        info = line(page, sync.trouble, 16, ORANGE, 18);
        wide(page, "Открыть бота", MINT, this::openBot);
        wide(page, "Вставить код", PANEL, () -> fromClipboard(true));
        line(page, "Телефон и компьютер с ботом должны быть в одной домашней сети. Снимки идут напрямую, "
            + "ключи моделей на телефоне не нужны.", 14, GRAY, 18);
    }

    private void openBot() {
        try {
            startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(BOT)));
        } catch (RuntimeException e) {
            toast("Открой Telegram и отправь боту /capture");
        }
    }

    private void fromClipboard(boolean asked) {
        ClipboardManager clipboard = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
        ClipData clip = clipboard == null ? null : clipboard.getPrimaryClip();
        CharSequence text = clip == null || clip.getItemCount() == 0 ? "" : clip.getItemAt(0).coerceToText(this);
        Matcher match = PAIR.matcher(text == null ? "" : text);
        if (!match.find()) {
            if (asked) toast("В буфере нет кода. Отправь боту /capture и нажми «Скопировать код».");
            return;
        }
        if (!asked && tried.equals(match.group())) return;
        tried = match.group();
        if (page == Page.CONNECT) {
            info.setTextColor(MINT);
            info.setText("Подключаюсь…");
        }
        try {
            Link link = new Link(match.group(1), Integer.parseInt(match.group(2)), match.group(3), "");
            sync.pair(link, match.group(4), (answer, problem) -> {
                if (problem.isEmpty()) {
                    toast("Готово, телефон подключён");
                    camera();
                } else if (page == Page.CONNECT) {
                    info.setTextColor(ORANGE);
                    info.setText(problem);
                } else {
                    toast(problem);
                }
            });
        } catch (IOException e) {
            toast(e.getMessage());
        }
    }

    private void settings() {
        screen(Page.SETTINGS, this::camera);
        title("Настройки");
        LinearLayout page = scroll();
        boolean fine = sync.trouble.isEmpty();
        line(page, "Связь с ботом", 19, WHITE, 12);
        line(page, fine ? "✓  " + store.prefs.getString("site", "Мастерская") + " · " + store.prefs.getString("host", "")
            : sync.trouble, 16, fine ? MINT : ORANGE, 6);
        if (!fine) {
            line(page, (Link.vpn() ? "На телефоне включён VPN. Разреши в нём локальную сеть или выключи на время разбора. "
                : "Проверь, что телефон в домашнем Wi-Fi. ") + "Кадры сохраняются и уйдут сами, когда связь появится.",
                15, GRAY, 6);
            Button search = wide(page, "Найти компьютер в сети", MINT, () -> {
            });
            search.setOnClickListener(v -> {
                search.setEnabled(false);
                search.setText("Ищу, до 15 секунд…");
                sync.find((answer, problem) -> {
                    toast(problem.isEmpty() ? "Нашёл" : problem);
                    if (this.page == Page.SETTINGS) settings();
                });
            });
        }
        int unsent = store.unsent();
        if (unsent > 0) wide(page, "Отправить файлом через Telegram · " + unsent, VIOLET, this::share);
        CheckBox aloud = add(page, new CheckBox(this), -1, -2, 0, 20);
        aloud.setText("Говорить вслух, куда положить");
        aloud.setTextColor(WHITE);
        aloud.setTextSize(17);
        aloud.setChecked(store.prefs.getBoolean("aloud", true));
        aloud.setOnCheckedChangeListener((v, on) -> store.prefs.edit().putBoolean("aloud", on).apply());
        if (!speaker.ready()) line(page, "На телефоне нет русского голоса. Его ставят в настройках Android → Синтез речи.", 14, GRAY, 4);
        line(page, "Как снимать", 19, WHITE, 22);
        line(page, "Зажми кнопку или громкость, назови вещь и отпусти. Короткое нажатие делает фото без голоса. "
            + "Фон, линейка и обрезка не нужны.\n\nКоснись изображения, чтобы навести резкость.\n\n"
            + "Сними QR с наклейки на коробке, и дальше всё пойдёт в неё.\n\n"
            + "«Раскладка» находит до 12 вещей на одном кадре. Перечисли их подряд, если хочешь точнее.", 15, GRAY, 6);
        line(page, "Подключение", 19, WHITE, 22);
        wide(page, "Вставить новый код", PANEL, () -> fromClipboard(true));
        wide(page, "Отключить этот телефон", PANEL, () -> new AlertDialog.Builder(this)
            .setTitle("Отключить телефон?").setMessage("Записи в учёте останутся. Неотправленные кадры останутся на телефоне.")
            .setPositiveButton("Отключить", (d, w) -> {
                store.disconnect();
                connect();
            }).setNegativeButton("Отмена", null).show());
        line(page, "Версия 2.0", 13, GRAY, 16);
    }

    private void share() {
        List<Shot> waiting = new ArrayList<>();
        for (Shot shot : store.shots) if (shot.status.equals(Shot.NEW) && shot.photo && !shot.recording) waiting.add(shot);
        toast("Собираю файл…");
        store.disk.execute(() -> {
            try {
                List<File> parts = Pack.write(store, waiting);
                store.main.post(() -> {
                    ArrayList<Uri> uris = new ArrayList<>();
                    for (File part : parts) uris.add(Exports.uri(part));
                    if (uris.isEmpty() || isDestroyed()) return;
                    Intent intent = new Intent(uris.size() == 1 ? Intent.ACTION_SEND : Intent.ACTION_SEND_MULTIPLE)
                        .setType("application/zip").addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
                    if (uris.size() == 1) intent.putExtra(Intent.EXTRA_STREAM, uris.get(0));
                    else intent.putParcelableArrayListExtra(Intent.EXTRA_STREAM, uris);
                    ClipData clip = ClipData.newRawUri("Duck Capture", uris.get(0));
                    for (int i = 1; i < uris.size(); i++) clip.addItem(new ClipData.Item(uris.get(i)));
                    intent.setClipData(clip);
                    startActivity(Intent.createChooser(intent, "В тему «Мастерская»"));
                });
            } catch (IOException | OutOfMemoryError e) {
                store.main.post(() -> toast("Не удалось собрать файл. Проверь свободное место."));
            }
        });
    }

    // ---- camera

    private void camera() {
        if (!store.paired()) {
            connect();
            return;
        }
        screen(Page.CAMERA, null);
        drawn = "";
        LinearLayout head = row(root, 0);
        target = add(head, button("", VIOLET, () -> places(this::camera, true, this::choose)), 0, dp(54), 1, 0);
        target.setTextSize(17);
        target.setMaxLines(1);
        target.setEllipsize(TextUtils.TruncateAt.END);
        Button more = add(head, button("⚙", PANEL, this::settings), dp(54), dp(54), 0, 8);
        more.setTextSize(20);
        more.setContentDescription("Настройки");
        info = line(root, "", 15, GRAY, 8);
        info.setOnClickListener(v -> {
            if (!sync.trouble.isEmpty()) settings();
            else if (store.doubtful() > 0) doubts();
        });
        lens = add(root, new Lens(this, this), -1, 0, 1, 8);
        result = add(root, box(false), -1, -2, 0, 8);
        LinearLayout modes = row(root, 8);
        single = chip(modes, "Одна вещь", PANEL, () -> mode(false));
        spread = chip(modes, "Раскладка", PANEL, () -> mode(true));
        LinearLayout bottom = row(root, 8);
        shutter = add(bottom, button("", MINT, () -> {
            press(0);
            release();
        }), 0, dp(86), 1.9f, 0);
        shutter.setTextSize(19);
        shutter.setOnTouchListener((view, event) -> {
            int action = event.getActionMasked(), id = 10 + event.getPointerId(event.getActionIndex());
            if (action == MotionEvent.ACTION_DOWN) press(id);
            else if (action == MotionEvent.ACTION_CANCEL
                || (action == MotionEvent.ACTION_UP || action == MotionEvent.ACTION_POINTER_UP) && held == id) release();
            return true;
        });
        roll = add(bottom, button("", PANEL, () -> {
            onlyDoubts = false;
            list();
        }), 0, dp(86), 1, 8);
        render();
        if (resumed) lens.start();
    }

    private void mode(boolean many) {
        store.prefs.edit().putBoolean("spread", many).apply();
        render();
    }

    private void choose(String code) {
        store.prefs.edit().putString("target", code).apply();
        camera();
    }

    private void press(int control) {
        if (held != -1 || starting || lens == null || !resumed) return;
        if (!permission(Manifest.permission.CAMERA)) {
            requestPermissions(new String[]{Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO}, 1);
            return;
        }
        if (store.target().isEmpty()) {
            places(this::camera, true, this::choose);
            return;
        }
        held = control;
        starting = true;
        notice = "";
        speaker.quiet();
        shutter.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS);
        Shot shot = store.begin(store.target(), store.prefs.getBoolean("spread", false));
        // Listen from the very press. The camera may still be busy with the previous photo.
        if (permission(Manifest.permission.RECORD_AUDIO)) {
            shot.recording = true;
            try {
                voice = new Voice(store.sound(shot), useful -> store.main.post(() -> {
                    shot.recording = false;
                    shot.sound = useful;
                    if (store.find(shot.id) != null && shot.photo) store.save(shot);
                    sync.kick();
                }));
                spoken = shot;
                meter();
            } catch (IOException e) {
                shot.recording = false;
                notice = "Микрофон занят, снимаю без голоса";
            }
        }
        render();
        shoot(shot, SystemClock.elapsedRealtime());
    }

    /** The camera needs half a second between photos. A quick next press waits for it. */
    private void shoot(Shot shot, long since) {
        if (lens == null || !resumed || SystemClock.elapsedRealtime() - since > 3000) {
            starting = false;
            failed(shot);
            return;
        }
        if (!lens.ready()) {
            store.main.postDelayed(() -> shoot(shot, since), 40);
            return;
        }
        starting = false;
        lens.shoot(data -> {
            if (data != null) store.photo(shot, data, sync::kick);
            else failed(shot);
        });
        lens.setAlpha(.35f);
        lens.animate().alpha(1).setDuration(180);
    }

    private void failed(Shot shot) {
        if (voice != null && spoken == shot) {
            voice.drop();
            voice = null;
            spoken = null;
        }
        store.remove(shot);
        notice = "Кадр не получился, нажми ещё раз";
        render();
    }

    private void release() {
        held = -1;
        if (voice == null) return;
        voice.stop();
        voice = null;
        spoken = null;
        render();
        if (!silent.isEmpty()) {
            speaker.say(silent);
            silent = "";
        }
    }

    private void meter() {
        if (voice == null || page != Page.CAMERA) return;
        long seconds = (SystemClock.elapsedRealtime() - voice.start) / 1000;
        int bars = Math.min(10, (int) Math.sqrt(voice.level / 90.0));
        shutter.setText("●  " + seconds + " с · отпусти\n" + "▮▮▮▮▮▮▮▮▮▮".substring(0, bars) + "··········".substring(bars));
        store.main.postDelayed(this::meter, 90);
    }

    private static boolean volume(int code) {
        return code == KeyEvent.KEYCODE_VOLUME_UP || code == KeyEvent.KEYCODE_VOLUME_DOWN;
    }

    @Override
    public boolean onKeyDown(int code, KeyEvent event) {
        if (page != Page.CAMERA || !volume(code)) return super.onKeyDown(code, event);
        if (event.getRepeatCount() == 0) press(1000 + code);
        return true;
    }

    @Override
    public boolean onKeyUp(int code, KeyEvent event) {
        if (page != Page.CAMERA || !volume(code)) return super.onKeyUp(code, event);
        if (held == 1000 + code) release();
        return true;
    }

    public void status(String message) {
        notice = message;
        render();
    }

    /** Sync.News: a frame has been recognized and recorded. */
    public void ready(Shot shot) {
        last = shot.id;
        Vibrator vibrator = (Vibrator) getSystemService(Context.VIBRATOR_SERVICE);
        if (vibrator != null && resumed) {
            vibrator.vibrate(shot.doubtful() ? VibrationEffect.createWaveform(new long[]{0, 50, 90, 50}, -1)
                : VibrationEffect.createOneShot(35, VibrationEffect.DEFAULT_AMPLITUDE));
        }
        if (resumed && page == Page.CAMERA && store.prefs.getBoolean("aloud", true)) {
            if (voice == null) speaker.say(Speaker.phrase(shot));
            else silent = Speaker.phrase(shot);
        }
        render();
    }

    /** Sync.News: the photo was a label on a box. */
    public void place(String code) {
        String text = "Складываю в " + store.title(code);
        toast(text);
        if (resumed && store.prefs.getBoolean("aloud", true)) speaker.say(text);
        render();
    }

    private void render() {
        if (isDestroyed()) return;
        if (!store.paired() && page != Page.CONNECT) {
            connect();
            return;
        }
        if (page == Page.LIST) fill();
        if (page != Page.CAMERA) return;
        target.setText("→  " + store.title(store.target()));
        int waiting = store.waiting(), unsent = store.unsent(), doubts = store.doubtful();
        String text = !store.warning.isEmpty() ? store.warning : !notice.isEmpty() ? notice
            : !sync.trouble.isEmpty() ? sync.trouble + (unsent > 0 ? " · ждут отправки " + unsent : "")
            : waiting > 0 ? "Распознаю · " + waiting + (doubts > 0 ? "   ·   уточнить " + doubts : "")
            : doubts > 0 ? "Уточнить · " + doubts + "  ›" : "Готов снимать";
        info.setText(text);
        info.setTextColor(!store.warning.isEmpty() || !notice.isEmpty() || !sync.trouble.isEmpty() || waiting == 0 && doubts > 0
            ? ORANGE : waiting > 0 ? VIOLET : GRAY);
        boolean many = store.prefs.getBoolean("spread", false);
        paint(single, many ? PANEL : VIOLET);
        paint(spread, many ? VIOLET : PANEL);
        roll.setText("Список\n" + today());
        if (voice == null) {
            paint(shutter, MINT);
            shutter.setText(!permission(Manifest.permission.RECORD_AUDIO) ? "Снять" : many ? "Зажми и перечисли" : "Зажми и назови");
        } else {
            paint(shutter, RED);
        }
        Shot shot = store.find(last);
        String key = shot == null ? "none" : shot.json().toString();
        if (key.equals(drawn)) return;
        drawn = key;
        result.removeAllViews();
        if (shot != null) outcome(result, shot);
    }

    private int today() {
        long since = System.currentTimeMillis() - 12 * 3600_000L;
        int n = 0;
        for (Shot shot : store.shots) if (shot.time > since) n += Math.max(1, shot.cards.size());
        return n;
    }

    /** The answer to the only question that matters now: where does it go. */
    private void outcome(LinearLayout parent, Shot shot) {
        LinearLayout panel = add(parent, box(false), -1, -2, 0, 0);
        panel.setBackground(shape(PANEL, 18));
        panel.setPadding(dp(12), dp(8), dp(12), dp(10));
        boolean gone = !shot.cards.isEmpty();
        for (Shot.Card card : shot.cards) gone &= card.gone;
        if (gone) {
            line(panel, "Убрано из учёта", 16, GRAY, 0);
            return;
        }
        if (shot.cards.isEmpty()) {
            line(panel, shot.problem.isEmpty() ? "Кадр не записан" : shot.problem, 16, ORANGE, 0);
            LinearLayout actions = row(panel, 8);
            chip(actions, "Выбрать место", MINT, () -> places(this::camera, true, code -> retry(shot, code)));
            chip(actions, "Удалить", BG, () -> remove(shot, -1)).setTextColor(ORANGE);
            return;
        }
        if (shot.cards.size() > 1) {
            line(panel, "Записал · " + shot.cards.size(), 20, MINT, 0);
            for (int i = 0; i < Math.min(5, shot.cards.size()); i++) {
                Shot.Card card = shot.cards.get(i);
                TextView text = line(panel, card.shortPlace() + "  ←  " + card.name + times(card), 15,
                    card.doubt.isEmpty() ? WHITE : ORANGE, 3);
                text.setMaxLines(1);
                text.setEllipsize(TextUtils.TruncateAt.END);
            }
            LinearLayout actions = row(panel, 8);
            chip(actions, "Весь список", BG, this::list).setTextColor(WHITE);
            chip(actions, "Убрать все", BG, () -> remove(shot, -1)).setTextColor(ORANGE);
            return;
        }
        Shot.Card card = shot.cards.get(0);
        LinearLayout top = row(panel, 0);
        TextView place = line(top, card.shortPlace(), 40, MINT, 0);
        place.setLayoutParams(new LinearLayout.LayoutParams(-2, -2));
        LinearLayout words = add(top, box(false), 0, -2, 1, 14);
        TextView name = line(words, card.name + times(card), 18, WHITE, 0);
        name.setMaxLines(2);
        name.setEllipsize(TextUtils.TruncateAt.END);
        if (!card.label.isEmpty()) line(words, card.label, 14, GRAY, 1).setMaxLines(1);
        if (card.fresh) line(words, "Новая ячейка, наклей подпись", 14, VIOLET, 1).setMaxLines(1);
        if (!card.twin.isEmpty()) line(panel, "Похожая уже есть · " + card.twin, 14, ORANGE, 4);
        if (!card.doubt.isEmpty()) line(panel, card.doubt, 15, ORANGE, 4);
        LinearLayout actions = row(panel, 8);
        if (!card.doubt.isEmpty()) chip(actions, "Верно", MINT, () -> change(shot, 0, new JSONObject(), null));
        chip(actions, "Исправить", BG, () -> edit(shot, 0, this::camera)).setTextColor(WHITE);
        chip(actions, "Убрать", BG, () -> remove(shot, 0)).setTextColor(ORANGE);
    }

    private static String times(Shot.Card card) {
        return (card.qty > 1 ? "  × " + card.qty : "") + (card.merged > 0 ? "  (+" + card.merged + ")" : "");
    }

    // ---- corrections

    private void change(Shot shot, int index, JSONObject fields, Runnable done) {
        sync.call(link -> link.post("/v2/frames/" + shot.id + "/edit", fields.put("index", index)), (answer, problem) -> {
            if (!problem.isEmpty()) toast(problem);
            else if (done != null) done.run();
        });
    }

    private void remove(Shot shot, int index) {
        if (shot.status.equals(Shot.NEW) || shot.status.equals(Shot.REFUSED)) {
            store.remove(shot);
            return;
        }
        sync.call(link -> link.post("/v2/frames/" + shot.id + "/delete",
            index < 0 ? new JSONObject() : new JSONObject().put("index", index)), (answer, problem) -> {
            if (!problem.isEmpty()) toast(problem);
        });
    }

    private void retry(Shot shot, String code) {
        if (page != Page.CAMERA) camera();
        if (shot.status.equals(Shot.REFUSED)) {
            shot.target = code;
            shot.status = Shot.NEW;
            shot.problem = "";
            shot.next = 0;
            store.save(shot);
            sync.kick();
            return;
        }
        sync.call(link -> link.send("/v2/frames/" + shot.id + "/again", new JSONObject().put("target", code), null, null),
            (answer, problem) -> {
                if (!problem.isEmpty()) toast(problem);
            });
    }

    // ---- list

    private void doubts() {
        onlyDoubts = true;
        list();
    }

    private void list() {
        screen(Page.LIST, this::camera);
        title("Снято");
        filter = wide(root, "", PANEL, () -> {
            onlyDoubts = !onlyDoubts;
            fill();
        });
        rows = add(root, new ListView(this), -1, 0, 1, 10);
        rows.setDivider(new ColorDrawable(Color.TRANSPARENT));
        rows.setDividerHeight(dp(8));
        rows.setAdapter(new Roll());
        fill();
    }

    private void fill() {
        entries.clear();
        for (int i = store.shots.size() - 1; i >= 0; i--) {
            Shot shot = store.shots.get(i);
            if (shot.cards.isEmpty()) {
                if (!onlyDoubts || shot.doubtful()) entries.add(new Object[]{shot, -1});
                continue;
            }
            for (int n = 0; n < shot.cards.size(); n++) {
                Shot.Card card = shot.cards.get(n);
                if (!card.gone && (!onlyDoubts || !card.doubt.isEmpty())) entries.add(new Object[]{shot, n});
            }
        }
        int doubts = store.doubtful();
        filter.setText(onlyDoubts ? "Показать все" : doubts > 0 ? "Только с вопросами · " + doubts : "Вопросов нет");
        paint(filter, onlyDoubts ? VIOLET : PANEL);
        ((BaseAdapter) rows.getAdapter()).notifyDataSetChanged();
    }

    private final class Roll extends BaseAdapter {
        public int getCount() {
            return Math.max(1, entries.size());
        }

        public Object getItem(int position) {
            return position < entries.size() ? entries.get(position) : null;
        }

        public long getItemId(int position) {
            return position;
        }

        public View getView(int position, View old, ViewGroup parent) {
            if (entries.isEmpty()) {
                TextView empty = new TextView(MainActivity.this);
                empty.setText(onlyDoubts ? "Всё понятно, уточнять нечего" : "Здесь появятся снятые вещи");
                empty.setTextColor(GRAY);
                empty.setTextSize(17);
                return empty;
            }
            Shot shot = (Shot) entries.get(position)[0];
            int index = (Integer) entries.get(position)[1];
            Shot.Card card = index < 0 ? null : shot.cards.get(index);
            LinearLayout item = box(true);
            item.setBackground(shape(PANEL, 16));
            item.setPadding(dp(8), dp(8), dp(12), dp(8));
            ImageView image = add(item, new ImageView(MainActivity.this), dp(68), dp(68), 0, 0);
            image.setScaleType(ImageView.ScaleType.CENTER_CROP);
            thumb(image, shot, card);
            LinearLayout words = add(item, box(false), 0, -2, 1, 11);
            if (card == null) {
                line(words, shot.words.isEmpty() ? "Кадр" : shot.words, 16, WHITE, 0).setMaxLines(2);
                line(words, shot.status.equals(Shot.NEW) ? "Ждёт отправки" : shot.waiting() ? "Распознаю…" : shot.problem, 14,
                    shot.waiting() ? VIOLET : ORANGE, 3);
            } else {
                line(words, card.name + times(card), 16, WHITE, 0).setMaxLines(2);
                line(words, card.doubt.isEmpty() ? (card.category.isEmpty() ? card.code : card.category) : card.doubt, 14,
                    card.doubt.isEmpty() ? GRAY : ORANGE, 3).setMaxLines(2);
                TextView place = line(item, card.shortPlace(), 21, MINT, 0);
                place.setLayoutParams(new LinearLayout.LayoutParams(-2, -2));
            }
            item.setOnClickListener(v -> {
                if (card != null) edit(shot, index, MainActivity.this::list);
                else if (!shot.waiting()) places(MainActivity.this::list, true, code -> retry(shot, code));
                else new AlertDialog.Builder(MainActivity.this).setTitle("Удалить этот кадр?")
                        .setPositiveButton("Удалить", (d, w) -> remove(shot, -1)).setNegativeButton("Отмена", null).show();
            });
            return item;
        }
    }

    private Bitmap cut(Shot shot, Shot.Card card, int side) {
        Bitmap bitmap = Store.picture(store.preview(shot), 900);
        if (bitmap == null || card == null || card.box == null) return bitmap;
        int w = bitmap.getWidth(), h = bitmap.getHeight();
        int x0 = card.box[0] * w / 1000, y0 = card.box[1] * h / 1000, x1 = card.box[2] * w / 1000, y1 = card.box[3] * h / 1000;
        int pad = Math.max(10, Math.max(x1 - x0, y1 - y0) / 8);
        x0 = Math.max(0, x0 - pad);
        y0 = Math.max(0, y0 - pad);
        x1 = Math.min(w, x1 + pad);
        y1 = Math.min(h, y1 + pad);
        if (x1 - x0 < 8 || y1 - y0 < 8) return bitmap;
        return Bitmap.createBitmap(bitmap, x0, y0, x1 - x0, y1 - y0);
    }

    private void thumb(ImageView view, Shot shot, Shot.Card card) {
        String key = shot.id + (card == null ? "" : card.code);
        view.setTag(key);
        Bitmap known = thumbs.get(key);
        if (known != null) {
            view.setImageBitmap(known);
            return;
        }
        painter.execute(() -> {
            Bitmap image = cut(shot, card, 200);
            if (image == null) return;
            float scale = Math.min(1f, 220f / Math.min(image.getWidth(), image.getHeight()));
            Bitmap small = Bitmap.createScaledBitmap(image, Math.max(1, Math.round(image.getWidth() * scale)),
                Math.max(1, Math.round(image.getHeight() * scale)), true);
            store.main.post(() -> {
                thumbs.put(key, small);
                if (key.equals(view.getTag())) view.setImageBitmap(small);
            });
        });
    }

    // ---- one card

    private void edit(Shot shot, int index, Runnable onBack) {
        if (index >= shot.cards.size()) {
            onBack.run();
            return;
        }
        Shot.Card card = shot.cards.get(index);
        screen(Page.EDIT, onBack);
        title(card.code + " · " + card.place);
        LinearLayout page = scroll();
        ImageView image = add(page, new ImageView(this), -1, dp(190), 0, 4);
        image.setScaleType(ImageView.ScaleType.FIT_CENTER);
        image.setBackground(shape(PANEL, 16));
        painter.execute(() -> {
            Bitmap bitmap = cut(shot, card, 900);
            store.main.post(() -> image.setImageBitmap(bitmap));
        });
        if (!card.doubt.isEmpty()) line(page, card.doubt, 16, ORANGE, 8);
        if (!shot.words.isEmpty()) line(page, "Ты сказал: " + shot.words, 14, GRAY, 6);

        Button speak = wide(page, "🎤  Зажми и назови заново", VIOLET, () -> toast("Удерживай кнопку и говори"));
        Voice[] again = new Voice[1];
        File sound = new File(store.dir, "again.wav");
        speak.setOnTouchListener((view, event) -> {
            int action = event.getActionMasked();
            if (action == MotionEvent.ACTION_DOWN && again[0] == null) {
                if (!permission(Manifest.permission.RECORD_AUDIO)) {
                    requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, 2);
                    return true;
                }
                speaker.quiet();
                try {
                    again[0] = new Voice(sound, useful -> store.main.post(() -> {
                        if (!useful) {
                            toast("Не слышно. Удерживай кнопку и говори.");
                            return;
                        }
                        sync.call(link -> link.send("/v2/frames/" + shot.id + "/again",
                            new JSONObject().put("words", ""), null, sound), (answer, problem) -> {
                            if (problem.isEmpty()) onBack.run();
                            else toast(problem);
                        });
                    }));
                    paint(speak, RED);
                    speak.setText("●  Говори, потом отпусти");
                } catch (IOException e) {
                    toast("Микрофон занят");
                }
            } else if (action == MotionEvent.ACTION_UP || action == MotionEvent.ACTION_CANCEL) {
                if (again[0] != null) again[0].stop();
                again[0] = null;
                paint(speak, VIOLET);
                speak.setText("🎤  Зажми и назови заново");
            }
            return true;
        });
        if (shot.cards.size() > 1) line(page, "Голосом перечисли все вещи кадра, распознаю его целиком.", 13, GRAY, 4);

        EditText name = field(page, "Название", card.name, 90);
        line(page, "Сколько", 14, GRAY, 14);
        LinearLayout count = row(page, 5);
        EditText qty = new EditText(this);
        qty.setText(String.valueOf(card.qty));
        qty.setInputType(InputType.TYPE_CLASS_NUMBER);
        qty.setFilters(new InputFilter[]{new InputFilter.LengthFilter(6)});
        qty.setGravity(Gravity.CENTER);
        qty.setTextColor(WHITE);
        qty.setTextSize(20);
        qty.setBackground(shape(PANEL, 12));
        add(count, button("−", PANEL, () -> qty.setText(String.valueOf(Math.max(1, number(qty) - 1)))), dp(64), dp(52), 0, 0).setTextSize(24);
        add(count, qty, 0, dp(52), 1, 8);
        add(count, button("+", PANEL, () -> qty.setText(String.valueOf(number(qty) + 1))), dp(64), dp(52), 0, 8).setTextSize(22);

        String[] chosen = {"", card.category};
        line(page, "Где лежит", 14, GRAY, 14);
        Button where = wide(page, card.place + (card.label.isEmpty() ? "" : " " + card.label), PANEL, () -> {
        });
        where.setOnClickListener(v -> places(null, false, code -> {
            chosen[0] = code;
            where.setText(store.title(code));
        }));
        line(page, "Группа", 14, GRAY, 14);
        Button group = wide(page, card.category.isEmpty() ? "Выбрать" : card.category, PANEL, () -> {
        });
        group.setOnClickListener(v -> {
            String[] names = new String[store.groups.length()];
            for (int i = 0; i < names.length; i++) names[i] = store.groups.optString(i);
            if (names.length == 0) return;
            new AlertDialog.Builder(this).setTitle("Группа").setItems(names, (d, i) -> {
                chosen[1] = names[i];
                group.setText(names[i]);
            }).show();
        });
        EditText notes = field(page, "Модель и заметки", card.notes, 200);
        Button save = wide(page, "Сохранить", MINT, () -> {
        });
        save.setTextSize(17);
        save.setOnClickListener(v -> {
            String text = name.getText().toString().trim();
            if (text.isEmpty() || number(qty) < 1) {
                toast("Проверь название и количество");
                return;
            }
            JSONObject fields = new JSONObject();
            try {
                fields.put("name", text).put("qty", number(qty)).put("category", chosen[1])
                    .put("notes", notes.getText().toString().trim());
                if (!chosen[0].isEmpty()) fields.put("target", chosen[0]);
            } catch (org.json.JSONException impossible) {
                throw new IllegalStateException(impossible);
            }
            save.setEnabled(false);
            save.setText("Сохраняю…");
            sync.call(link -> link.post("/v2/frames/" + shot.id + "/edit", fields.put("index", index)), (answer, problem) -> {
                if (problem.isEmpty()) {
                    if (this.page == Page.EDIT) onBack.run();
                    return;
                }
                save.setEnabled(true);
                save.setText("Сохранить");
                toast(problem);
            });
        });
        wide(page, "Убрать из учёта", PANEL, () -> {
            remove(shot, index);
            onBack.run();
        }).setTextColor(ORANGE);
    }

    private static int number(EditText view) {
        try {
            return Integer.parseInt(view.getText().toString().trim());
        } catch (NumberFormatException e) {
            return 0;
        }
    }

    // ---- places

    /** onBack == null opens a dialog over the current page, so that an unfinished card is not lost. */
    private void places(Runnable onBack, boolean auto, Pick pick) {
        AlertDialog[] dialog = new AlertDialog[1];
        LinearLayout content;
        if (onBack == null) {
            ScrollView view = new ScrollView(this);
            content = box(false);
            content.setBackgroundColor(BG);
            content.setPadding(dp(14), dp(8), dp(14), dp(20));
            view.addView(content);
            dialog[0] = new AlertDialog.Builder(this).setView(view).setNegativeButton("Отмена", null).create();
        } else {
            screen(Page.PLACES, onBack);
            title("Куда складываем?");
            content = scroll();
        }
        Pick use = code -> {
            if (dialog[0] != null) dialog[0].dismiss();
            pick.use(code);
        };
        boolean organizer = false;
        for (int i = 0; i < store.places.length(); i++) {
            JSONObject place = store.places.optJSONObject(i);
            if (place == null) continue;
            String code = place.optString("code"), name = code + "  " + place.optString("name");
            boolean full = place.optBoolean("full");
            if (place.optString("kind").equals("organizer")) {
                organizer = true;
                line(content, "🗄  " + name, 19, WHITE, 18);
                if (auto) wide(content, "Ячейку выбери сам", MINT, () -> use.use(Store.AUTO + code));
                cells(content, code, place.optJSONArray("cells"), use);
                continue;
            }
            boolean shelf = place.optString("kind").equals("shelf");
            String cabinet = place.optString("where").split(" ")[0];
            Button button = wide(content, (place.optBoolean("inbox") ? "📥  " : shelf ? "🪜  " : "📦  ") + name
                + (shelf ? "  ·  " + cabinet : "") + "  ·  " + place.optInt("count") + (full ? "  ·  заполнено" : ""),
                PANEL, () -> use.use(code));
            button.setGravity(Gravity.CENTER_VERTICAL | Gravity.START);
            button.setPadding(dp(16), 0, dp(12), 0);
            button.setMaxLines(1);
            button.setEllipsize(TextUtils.TruncateAt.END);
            if (full) button.setTextColor(GRAY);
        }
        if (store.places.length() == 0) line(content, "Список мест появится, когда телефон свяжется с ботом.", 16, GRAY, 16);
        else if (!organizer) line(content, "Ящик с ячейками добавь в боте: /stock → «Ячейки». Тогда я сам буду говорить, "
            + "в какую ячейку класть.", 15, GRAY, 18);
        if (dialog[0] != null) dialog[0].show();
    }

    private void cells(LinearLayout parent, String organizer, JSONArray cells, Pick use) {
        if (cells == null) return;
        HorizontalScrollView view = add(parent, new HorizontalScrollView(this), -1, -2, 0, 8);
        LinearLayout grid = box(false);
        view.addView(grid);
        LinearLayout line = null;
        char letter = 0;
        for (int i = 0; i < cells.length(); i++) {
            JSONObject cell = cells.optJSONObject(i);
            String position = cell.optString("cell"), label = cell.optString("label");
            if (line == null || position.charAt(0) != letter) {
                letter = position.charAt(0);
                line = add(grid, box(true), -2, -2, 0, 6);
            }
            boolean free = label.isEmpty() && cell.optInt("count") == 0;
            Button button = add(line, button(position + (label.isEmpty() ? "" : "\n" + label), free ? BG : PANEL,
                () -> use.use(organizer + "-" + position)), dp(96), dp(64), 0, line.getChildCount() == 0 ? 0 : 6);
            button.setTextSize(11);
            button.setPadding(dp(3), 0, dp(3), 0);
            button.setMaxLines(3);
            button.setEllipsize(TextUtils.TruncateAt.END);
            button.setBreakStrategy(android.text.Layout.BREAK_STRATEGY_BALANCED);
            button.setHyphenationFrequency(android.text.Layout.HYPHENATION_FREQUENCY_FULL);
            button.setTextColor(free ? GRAY : WHITE);
            if (free) {
                GradientDrawable border = shape(BG, 12);
                border.setStroke(dp(1), PANEL);
                button.setBackground(border);
            }
        }
    }
}
