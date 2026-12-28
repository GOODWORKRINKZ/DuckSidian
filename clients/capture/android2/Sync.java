package org.ducksidian.capture2;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;
import java.io.IOException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Sends frames and asks for news. Started from the main thread, answers are applied there too.
 * A failure only postpones the next attempt. Nothing is thrown away and nobody has to press «repeat».
 */
final class Sync {
    interface Result {
        void done(JSONObject answer, String problem);
    }

    interface News {
        void ready(Shot shot);

        void place(String code);
    }

    private static final long[] PAUSES = {1000, 3000, 8000, 20000, 60000};
    private final Store store;
    private final ExecutorService uploads = Executors.newSingleThreadExecutor();
    private final ExecutorService polls = Executors.newSingleThreadExecutor();
    private final ExecutorService calls = Executors.newSingleThreadExecutor();
    private final Runnable tick = this::kick;
    private boolean sending, polling;
    private int failures;
    private long pollAt;
    boolean visible;
    /** Empty while the bot answers. */
    String trouble = "";
    News news;

    Sync(Store store) {
        this.store = store;
    }

    void kick() {
        store.main.removeCallbacks(tick);
        if (!store.paired()) return;
        long now = System.currentTimeMillis(), wait = 60000;
        if (!sending) {
            for (Shot shot : store.shots) {
                if (!shot.ready()) continue;
                if (shot.next <= now) {
                    upload(shot);
                    break;
                }
                wait = Math.min(wait, shot.next - now);
            }
        }
        if (!polling && (visible || store.waiting() > store.unsent())) {
            if (pollAt <= now) poll();
            else wait = Math.min(wait, pollAt - now);
        }
        store.main.postDelayed(tick, Math.max(100, wait));
    }

    private void upload(Shot shot) {
        sending = shot.sending = true;
        uploads.execute(() -> {
            JSONObject answer = null;
            IOException problem = null;
            try {
                JSONObject meta = new JSONObject().put("id", shot.id).put("target", shot.target)
                    .put("words", shot.words).put("spread", shot.spread);
                answer = store.link().send("/v2/frames", meta, store.photo(shot), shot.sound ? store.sound(shot) : null);
            } catch (IOException e) {
                problem = e;
            } catch (JSONException impossible) {
                problem = new IOException(impossible);
            }
            JSONObject json = answer;
            IOException failure = problem;
            store.main.post(() -> {
                sending = shot.sending = false;
                if (json != null) {
                    ok();
                    store.apply(json);
                    pollAt = 0;
                } else if (failure instanceof Link.Refused && ((Link.Refused) failure).code == 400) {
                    // The place has been removed, for example. Only the person can choose another one.
                    shot.status = Shot.REFUSED;
                    shot.problem = failure.getMessage();
                    store.save(shot);
                } else {
                    shot.next = System.currentTimeMillis() + PAUSES[Math.min(shot.tries++, PAUSES.length - 1)];
                    failed(failure);
                }
                kick();
            });
        });
    }

    private void poll() {
        polling = true;
        int after = store.prefs.getInt("rev", 0), stock = store.prefs.getInt("stock", -1);
        polls.execute(() -> {
            JSONObject answer = null;
            IOException problem = null;
            try {
                answer = store.link().get("/v2/state?after=" + after + "&stock=" + stock);
            } catch (IOException e) {
                problem = e;
            }
            JSONObject json = answer;
            IOException failure = problem;
            store.main.post(() -> {
                polling = false;
                if (json != null) {
                    ok();
                    store.places(json);
                    JSONArray frames = json.optJSONArray("frames");
                    for (int i = 0; frames != null && i < frames.length(); i++) {
                        JSONObject frame = frames.optJSONObject(i);
                        if (frame != null && frame.optString("status").equals("place")) {
                            String code = store.switched(frame);
                            if (!code.isEmpty() && news != null) news.place(code);
                            continue;
                        }
                        if (frame != null && store.apply(frame) && news != null) {
                            Shot shot = store.find(frame.optString("id"));
                            if (shot != null) news.ready(shot);
                        }
                    }
                    store.prefs.edit().putInt("rev", json.optInt("rev")).putInt("stock", json.optInt("stock")).apply();
                    store.refresh();
                } else {
                    failed(failure);
                }
                boolean busy = store.waiting() > 0;
                pollAt = System.currentTimeMillis() + (json == null ? PAUSES[Math.min(failures, 3)] : busy ? 900 : 4000);
                kick();
            });
        });
    }

    private void ok() {
        failures = 0;
        if (trouble.isEmpty()) return;
        trouble = "";
        for (Shot shot : store.shots) shot.next = 0;
        store.refresh();
    }

    private void failed(IOException e) {
        failures++;
        if (e instanceof Link.Refused && ((Link.Refused) e).code == 401) {
            store.disconnect();
            trouble = e.getMessage();
        } else if (e instanceof Link.Refused) {
            trouble = e.getMessage();
        } else {
            trouble = Link.vpn() ? "Нет связи с ботом · мешает VPN?" : "Нет связи с ботом";
        }
        store.refresh();
    }

    /** After the person has pressed something: try right now. */
    void hurry() {
        for (Shot shot : store.shots) shot.next = 0;
        pollAt = 0;
        kick();
    }

    interface Work {
        JSONObject run(Link link) throws IOException, JSONException;
    }

    /** A correction from the person. It is either accepted now or explained. */
    void call(Work work, Result result) {
        calls.execute(() -> {
            JSONObject answer = null;
            String problem = "";
            try {
                answer = work.run(store.link());
            } catch (Link.Refused e) {
                problem = e.getMessage();
            } catch (IOException | JSONException e) {
                problem = "Нет связи с ботом. Попробуй ещё раз.";
            }
            JSONObject json = answer;
            String text = problem;
            store.main.post(() -> {
                if (json != null && json.has("id")) store.apply(json);
                result.done(json, text);
                pollAt = 0;
                kick();
            });
        });
    }

    void pair(Link link, String code, Result result) {
        calls.execute(() -> {
            String token = "", problem = "";
            try {
                JSONObject body = new JSONObject().put("code", code).put("name", android.os.Build.MODEL);
                token = link.post("/v2/pair", body).getString("token");
            } catch (Link.Refused e) {
                problem = e.getMessage();
            } catch (IOException | JSONException e) {
                problem = "Не вижу компьютер с ботом. Телефон должен быть в домашнем Wi-Fi."
                    + (Link.vpn() ? " Включён VPN: разреши в нём локальную сеть или выключи на время разбора." : "");
            }
            String secret = token, text = problem;
            store.main.post(() -> {
                if (!secret.isEmpty()) {
                    store.connect(link, secret);
                    trouble = "";
                }
                result.done(null, text);
                hurry();
            });
        });
    }

    void find(Result result) {
        calls.execute(() -> {
            Link found = null;
            String problem = "";
            try {
                found = store.link().find();
            } catch (IOException e) {
                problem = e.getMessage();
            }
            Link link = found;
            String text = problem;
            store.main.post(() -> {
                if (link != null) {
                    store.prefs.edit().putString("host", link.host).apply();
                    hurry();
                }
                result.done(null, text);
            });
        });
    }
}
