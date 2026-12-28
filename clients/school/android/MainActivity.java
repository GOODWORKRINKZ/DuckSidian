package org.ducksidian.school;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Bundle;
import android.os.SystemClock;
import android.view.Gravity;
import android.view.View;
import android.view.WindowManager;
import android.webkit.CookieManager;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebStorage;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.UUID;
import org.json.JSONObject;
import org.json.JSONTokener;

public final class MainActivity extends Activity {
    private static final String FEED = "https://www.gosuslugi.ru/school/feed";
    private static final int EXPORT = 10;
    private static final int CHUNK = 65536;
    private WebView web;
    private TextView host;
    private Button save;
    private String session;
    private SchoolData pending;
    private long deadline;
    private final StringBuilder buffer = new StringBuilder();

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_SECURE);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(0xff103348);
        root.setOnApplyWindowInsetsListener((v, insets) -> {
            v.setPadding(insets.getSystemWindowInsetLeft(), insets.getSystemWindowInsetTop(),
                         insets.getSystemWindowInsetRight(), insets.getSystemWindowInsetBottom());
            return insets;
        });
        host = new TextView(this);
        host.setTextColor(0xffffffff);
        host.setTextSize(15);
        host.setGravity(Gravity.CENTER);
        host.setPadding(dp(6),dp(10),dp(6),dp(10));
        host.setText("Дневники · Подключение…");
        root.addView(host);
        web = new WebView(this);
        root.addView(web, new LinearLayout.LayoutParams(-1, 0, 1));
        LinearLayout bar = new LinearLayout(this);
        bar.setPadding(dp(6),dp(5),dp(6),dp(5));
        bar.setGravity(Gravity.CENTER_VERTICAL);
        root.addView(bar);
        button(bar, "Лента", false, v -> {
            if (session == null) web.loadUrl(FEED);
        });
        save = button(bar, "Собрать всё", true, v -> {
            if (session != null) {
                cancel();
                web.loadUrl(FEED);
            } else if (pending != null) {
                review();
            } else {
                start();
            }
        });
        save.setEnabled(false);
        button(bar, "Очистить", false, v -> clearSession());
        setContentView(root);

        WebSettings settings = web.getSettings();
        settings.setAllowFileAccess(false);
        settings.setAllowContentAccess(false);
        settings.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);
        settings.setJavaScriptCanOpenWindowsAutomatically(false);
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setSafeBrowsingEnabled(true);
        CookieManager.getInstance().setAcceptThirdPartyCookies(web, false);
        web.setWebChromeClient(new WebChromeClient());
        web.setWebViewClient(new WebViewClient() {
            @Override public boolean shouldOverrideUrlLoading(WebView w, WebResourceRequest request) {
                if (!request.isForMainFrame()) return false;
                if (SchoolData.allowed(request.getUrl().toString(), false)) return false;
                note("Доступны только страницы Госуслуг по HTTPS.");
                return true;
            }
            @Override public void onPageStarted(WebView w, String url, Bitmap icon) {
                cancel();
                if (!SchoolData.allowed(url, false)) {
                    w.stopLoading();
                    host.setText("Переход заблокирован");
                } else {
                    host.setText("Загрузка · " + Uri.parse(url).getHost());
                }
                save.setEnabled(false);
            }
            @Override public void doUpdateVisitedHistory(WebView w, String url, boolean reload) {
                refresh(url);
            }
            @Override public void onPageFinished(WebView w, String url) { refresh(w.getUrl()); }
        });
        if (getPreferences(0).getBoolean("first", true)) {
            new AlertDialog.Builder(this).setTitle("Дневники детей")
                .setMessage("Это семейный помощник DuckSidian. Внутри откроется сайт Госуслуг в Android WebView. Вход отдельный от Chrome. Проверяйте адрес вверху.\n\nВ «Моей школе» нажмите «Собрать всё». Приложение переключит профили и предложит сохранить один JSON на устройстве. Для удаления сеанса сайта нажмите «Очистить».")
                .setCancelable(false).setNegativeButton("Выйти", (d, i) -> finish())
                .setPositiveButton("Открыть сайт", (d, i) -> {
                    getPreferences(0).edit().putBoolean("first", false).apply();
                    web.loadUrl(FEED);
                }).show();
        } else web.loadUrl(FEED);
    }

    private Button button(LinearLayout bar, String name, boolean main, View.OnClickListener click) {
        Button b = new Button(this);
        b.setText(name);
        b.setTextSize(14);
        b.setAllCaps(false);
        b.setMinimumWidth(0);
        b.setMinWidth(0);
        b.setPadding(dp(4),dp(4),dp(4),dp(4));
        GradientDrawable bg = new GradientDrawable();
        bg.setCornerRadius(dp(14));
        bg.setColor(main ? 0xffa0edcd : 0xff103348);
        b.setBackground(bg);
        b.setTextColor(main ? 0xff103348 : 0xffffffff);
        b.setOnClickListener(click);
        bar.addView(b, new LinearLayout.LayoutParams(0, -2, main ? 1.55f : 1f));
        return b;
    }

    private int dp(int value) { return Math.round(value * getResources().getDisplayMetrics().density); }
    private void note(String text) { Toast.makeText(this, text, Toast.LENGTH_LONG).show(); }
    private void refresh(String url) {
        boolean school = SchoolData.allowed(url, true);
        if (!school && session != null) cancel();
        if (SchoolData.allowed(url, false)) host.setText("https://" + Uri.parse(url).getHost());
        save.setText(session != null ? "Остановить" : pending != null ? "Сохранить" : "Собрать всё");
        save.setEnabled(school);
        save.setAlpha(school ? 1f : .45f);
    }

    private void clearSession() {
        new AlertDialog.Builder(this).setTitle("Очистить данные сайта?")
            .setMessage("Сеанс Госуслуг в этом приложении будет удалён. Сохранённые файлы и Chrome останутся без изменений.")
            .setNegativeButton("Отмена", null).setPositiveButton("Очистить", (d, i) -> {
                cancel();
                pending = null;
                web.stopLoading();
                web.clearHistory();
                web.clearCache(true);
                web.setWebViewClient(new WebViewClient());
                web.loadUrl("about:blank");
                WebStorage.getInstance().deleteAllData();
                CookieManager.getInstance().removeAllCookies(done -> {
                    CookieManager.getInstance().flush();
                    finish();
                });
            }).show();
    }

    private String asset(String name) throws IOException {
        try (InputStream input = getAssets().open(name); ByteArrayOutputStream out = new ByteArrayOutputStream()) {
            byte[] chunk = new byte[8192];
            int n;
            while ((n = input.read(chunk)) != -1) out.write(chunk, 0, n);
            return new String(out.toByteArray(), StandardCharsets.UTF_8);
        }
    }

    private void start() {
        if (!SchoolData.allowed(web.getUrl(), true)) return;
        try {
            String key = JSONObject.quote("ds-" + UUID.randomUUID().toString());
            String script = asset("session.js") + "(" + key + ",\n" + asset("collector.js") + "\n)";
            session = key;
            deadline = SystemClock.elapsedRealtime() + 300000;
            refresh(web.getUrl());
            web.evaluateJavascript(script, result -> {
                if (!key.equals(session)) return;
                if ("true".equals(result)) poll(key);
                else fail("Не удалось запустить сбор. Откройте ленту и повторите.");
            });
        } catch (IOException e) { fail("Не найден локальный сборщик."); }
    }

    private void poll(String key) {
        if (!key.equals(session)) return;
        if (!SchoolData.allowed(web.getUrl(), true) || SystemClock.elapsedRealtime() > deadline) {
            fail("Сбор прерван. Вернитесь в ленту и повторите.");
            return;
        }
        // Читается только временный результат этого запуска, небольшими порциями.
        String js = "(()=>{if(location.origin!=='https://www.gosuslugi.ru'||!location.pathname.startsWith('/school/'))return null;"
            + "const v=window[" + key + "];if(typeof v!=='string')return null;"
            + "return v.slice(" + buffer.length() + "," + (buffer.length() + CHUNK) + ")})()";
        web.evaluateJavascript(js, value -> {
            if (!key.equals(session)) return;
            try {
                Object part = new JSONTokener(value).nextValue();
                if (!(part instanceof String)) throw new IllegalStateException();
                String chunk = (String) part;
                if (chunk.isEmpty() && buffer.length() == 0) {
                    web.postDelayed(() -> poll(key), 400);
                    return;
                }
                buffer.append(chunk);
                if (buffer.length() > SchoolData.LIMIT + 256) throw new IllegalStateException();
                if (chunk.length() == CHUNK) {
                    web.post(() -> poll(key));
                    return;
                }
                JSONObject result = new JSONObject(buffer.toString());
                cancel();
                if (result.has("error")) {
                    String error = result.optString("error");
                    note(error.length() < 200 ? error : "Ошибка сбора. Повторите из ленты.");
                    return;
                }
                pending = new SchoolData(result.getJSONArray("blocks"));
                refresh(web.getUrl());
                review();
            } catch (Exception e) { fail("Не удалось проверить результат. Повторите сбор из ленты."); }
        });
    }

    private void cancel() {
        String key = session;
        session = null;
        buffer.setLength(0);
        if (key != null && SchoolData.allowed(web.getUrl(), true))
            web.evaluateJavascript("delete window[" + key + "]", null);
        refresh(web.getUrl());
    }

    private void fail(String text) { cancel(); note(text); }

    private void review() {
        new AlertDialog.Builder(this).setTitle("Проверьте выгрузку")
            .setMessage(pending.summary + "В файле будут имена и дневники детей. Прикрепите school.json в теме «Школа» без подписи и нажмите «Обновить дневник» в ответе бота.")
            .setCancelable(false)
            .setNegativeButton("Сбросить", (d, i) -> { pending = null; refresh(web.getUrl()); })
            .setPositiveButton("Сохранить JSON", (d, i) -> {
                Intent intent = new Intent(Intent.ACTION_CREATE_DOCUMENT)
                        .addCategory(Intent.CATEGORY_OPENABLE).setType("application/json")
                        .putExtra(Intent.EXTRA_TITLE, "school.json");
                startActivityForResult(intent, EXPORT);
            }).show();
    }

    @Override protected void onActivityResult(int requestCode, int resultCode, Intent intent) {
        super.onActivityResult(requestCode, resultCode, intent);
        if (requestCode != EXPORT || resultCode != RESULT_OK || pending == null
                || intent == null || intent.getData() == null) return;
        Uri uri = intent.getData();
        if (!"content".equals(uri.getScheme())) return;
        try (OutputStream out = getContentResolver().openOutputStream(uri, "wt")) {
            if (out == null) throw new IOException();
            out.write(pending.bytes);
        } catch (IOException | RuntimeException e) {
            note("Запись не удалась. Выберите другую папку.");
            return;
        }
        pending = null;
        refresh(web.getUrl());
        note("Файл сохранён. Отправьте его в тему «Школа» и нажмите «Обновить дневник».");
    }

    @Override public void onBackPressed() {
        if (session != null) { cancel(); web.loadUrl(FEED); }
        else if (web.canGoBack()) web.goBack();
        else super.onBackPressed();
    }

    @Override protected void onDestroy() {
        session = null;
        pending = null;
        web.destroy();
        super.onDestroy();
    }
}
