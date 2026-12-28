package org.ducksidian.capture2;

import android.content.Context;
import android.content.SharedPreferences;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Matrix;
import android.media.ExifInterface;
import android.os.Handler;
import android.os.Looper;
import android.util.AtomicFile;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.UUID;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** Shots on disk and the places of the workshop. Only the main thread changes them. */
final class Store {
    private static final int KEEP = 400;
    private static Store instance;

    static Store get(Context context) {
        if (instance == null) instance = new Store(context.getApplicationContext());
        return instance;
    }

    final SharedPreferences prefs;
    final File dir, exports;
    final Handler main = new Handler(Looper.getMainLooper());
    final ExecutorService disk = Executors.newSingleThreadExecutor();
    /** Oldest first. */
    final List<Shot> shots = new ArrayList<>();
    JSONArray places = new JSONArray(), groups = new JSONArray();
    Runnable changed;
    String warning = "";

    private Store(Context context) {
        prefs = context.getSharedPreferences("duck2", Context.MODE_PRIVATE);
        dir = new File(context.getFilesDir(), "shots");
        exports = new File(context.getFilesDir(), "exports");
        dir.mkdirs();
        exports.mkdirs();
        try {
            places = new JSONArray(prefs.getString("places", "[]"));
            groups = new JSONArray(prefs.getString("groups", "[]"));
        } catch (JSONException damaged) {
            prefs.edit().remove("places").remove("groups").remove("stock").apply();
        }
        load();
    }

    private void load() {
        File[] files = dir.listFiles((folder, name) -> name.matches("[a-f0-9]{32}\\.json"));
        if (files == null) return;
        for (File file : files) {
            try {
                Shot shot = Shot.read(new JSONObject(new String(new AtomicFile(file).readFully(), StandardCharsets.UTF_8)));
                shot.photo = photo(shot).isFile();
                shot.sound = shot.sound && sound(shot).isFile();
                if (shot.status.equals(Shot.NEW) && !shot.photo) wipe(shot);
                else shots.add(shot);
            } catch (IOException | JSONException e) {
                // A half-written card has no photo on the server either. Keep the picture for a manual look.
                file.delete();
            }
        }
        shots.sort((a, b) -> Long.compare(a.time, b.time));
        trim();
    }

    private void trim() {
        for (int i = 0; shots.size() > KEEP && i < shots.size(); ) {
            if (shots.get(i).waiting()) i++;
            else wipe(shots.remove(i));
        }
    }

    // ---- files

    File photo(Shot shot) {
        return new File(dir, shot.id + ".jpg");
    }

    File sound(Shot shot) {
        return new File(dir, shot.id + ".wav");
    }

    File preview(Shot shot) {
        return new File(dir, shot.id + "-s.jpg");
    }

    private File card(Shot shot) {
        return new File(dir, shot.id + ".json");
    }

    void save(Shot shot) {
        byte[] bytes = shot.json().toString().getBytes(StandardCharsets.UTF_8);
        File file = card(shot);
        disk.execute(() -> {
            try {
                write(file, bytes);
            } catch (IOException e) {
                main.post(() -> {
                    warning = "Нет места на телефоне";
                    refresh();
                });
            }
        });
        refresh();
    }

    private void wipe(Shot shot) {
        File[] files = {photo(shot), sound(shot), preview(shot), card(shot)};
        disk.execute(() -> {
            for (File file : files) new AtomicFile(file).delete();
        });
    }

    static void write(File file, byte[] bytes) throws IOException {
        AtomicFile atomic = new AtomicFile(file);
        FileOutputStream out = atomic.startWrite();
        try {
            out.write(bytes);
            atomic.finishWrite(out);
        } catch (IOException e) {
            atomic.failWrite(out);
            throw e;
        }
    }

    /** Upright picture that fits into side × side. */
    static Bitmap picture(File file, int side) {
        BitmapFactory.Options options = new BitmapFactory.Options();
        options.inJustDecodeBounds = true;
        BitmapFactory.decodeFile(file.getPath(), options);
        if (options.outWidth <= 0) return null;
        options.inSampleSize = Math.max(1, Integer.highestOneBit(Math.max(options.outWidth, options.outHeight) / side));
        options.inJustDecodeBounds = false;
        Bitmap bitmap = BitmapFactory.decodeFile(file.getPath(), options);
        if (bitmap == null) return null;
        Matrix matrix = new Matrix();
        float scale = Math.min(1f, side / (float) Math.max(bitmap.getWidth(), bitmap.getHeight()));
        matrix.postScale(scale, scale);
        try {
            int turn = new ExifInterface(file.getPath()).getAttributeInt(ExifInterface.TAG_ORIENTATION, 1);
            matrix.postRotate(turn == 6 ? 90 : turn == 3 ? 180 : turn == 8 ? 270 : 0);
        } catch (IOException ignored) {
            // No orientation tag.
        }
        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.getWidth(), bitmap.getHeight(), matrix, true);
    }

    static byte[] jpeg(Bitmap bitmap, int quality) {
        java.io.ByteArrayOutputStream out = new java.io.ByteArrayOutputStream();
        bitmap.compress(Bitmap.CompressFormat.JPEG, quality, out);
        return out.toByteArray();
    }

    // ---- shots

    Shot begin(String target, boolean spread) {
        Shot shot = new Shot(UUID.randomUUID().toString().replace("-", ""), System.currentTimeMillis());
        shot.target = target;
        shot.spread = spread;
        shots.add(shot);
        return shot;
    }

    void photo(Shot shot, byte[] data, Runnable done) {
        File file = photo(shot), small = preview(shot);
        disk.execute(() -> {
            try {
                write(file, data);
                Bitmap bitmap = picture(file, 900);
                if (bitmap == null) throw new IOException();
                write(small, jpeg(bitmap, 82));
                main.post(() -> {
                    if (!shots.contains(shot)) return;
                    shot.photo = true;
                    save(shot);
                    done.run();
                });
            } catch (IOException | OutOfMemoryError e) {
                main.post(() -> {
                    warning = "Кадр не записан, повтори";
                    remove(shot);
                });
            }
        });
    }

    void remove(Shot shot) {
        if (shots.remove(shot)) wipe(shot);
        refresh();
    }

    Shot find(String id) {
        for (int i = shots.size() - 1; i >= 0; i--) if (shots.get(i).id.equals(id)) return shots.get(i);
        return null;
    }

    /** What the bot knows about one frame. Returns true when the result is new for the person. */
    boolean apply(JSONObject json) {
        Shot shot = find(json.optString("id"));
        if (shot == null) return false;
        String status = json.optString("status", shot.status);
        if (status.equals("deleted")) {
            remove(shot);
            return false;
        }
        String before = shot.json().toString();
        boolean news = shot.waiting() && !status.equals(Shot.QUEUED);
        shot.status = status;
        shot.words = json.optString("words");
        shot.problem = json.optString("problem");
        shot.target = json.optString("target", shot.target);
        shot.cards(json.optJSONArray("cards"));
        if (!shot.status.equals(Shot.NEW)) {
            // The bot has its own copy now.
            File photo = photo(shot), sound = sound(shot);
            shot.photo = false;
            shot.sound = false;
            disk.execute(() -> {
                photo.delete();
                sound.delete();
            });
        }
        if (!before.equals(shot.json().toString())) save(shot);
        trim();
        return news;
    }

    /** The person has photographed a label. The frame is not a thing, it only changes the address. */
    String switched(JSONObject json) {
        Shot shot = find(json.optString("id"));
        String code = json.optString("target");
        if (shot == null) return "";
        remove(shot);
        if (!known(code)) return "";
        prefs.edit().putString("target", code).apply();
        return code;
    }

    int waiting() {
        int n = 0;
        for (Shot shot : shots) if (shot.waiting()) n++;
        return n;
    }

    int unsent() {
        int n = 0;
        for (Shot shot : shots) if (shot.status.equals(Shot.NEW)) n++;
        return n;
    }

    int doubtful() {
        int n = 0;
        for (Shot shot : shots) if (shot.doubtful()) n++;
        return n;
    }

    // ---- places

    static final String AUTO = "auto:";

    void places(JSONObject state) {
        JSONArray rows = state.optJSONArray("places");
        if (rows == null) return;
        places = rows;
        groups = state.optJSONArray("groups") == null ? new JSONArray() : state.optJSONArray("groups");
        prefs.edit().putString("places", places.toString()).putString("groups", groups.toString())
            .putString("site", state.optString("site")).apply();
        if (!known(target())) prefs.edit().remove("target").apply();
    }

    JSONObject place(String code) {
        for (int i = 0; i < places.length(); i++) {
            JSONObject row = places.optJSONObject(i);
            if (row != null && row.optString("code").equals(code)) return row;
        }
        return null;
    }

    boolean known(String target) {
        String code = target.startsWith(AUTO) ? target.substring(AUTO.length()) : target;
        int dash = code.indexOf('-');
        return place(dash > 0 ? code.substring(0, dash) : code) != null;
    }

    /** The last choice, then an organizer, then the open box for mixed things. */
    String target() {
        String saved = prefs.getString("target", "");
        if (!saved.isEmpty()) return saved;
        String first = "";
        for (int i = 0; i < places.length(); i++) {
            JSONObject row = places.optJSONObject(i);
            if (row == null || row.optBoolean("full")) continue;
            if (row.optString("kind").equals("organizer")) return AUTO + row.optString("code");
            if (first.isEmpty() || row.optBoolean("inbox")) first = row.optString("code");
        }
        return first;
    }

    String title(String target) {
        if (target.isEmpty()) return "Выбери место";
        boolean auto = target.startsWith(AUTO);
        String code = auto ? target.substring(AUTO.length()) : target;
        int dash = code.indexOf('-');
        JSONObject row = place(dash > 0 ? code.substring(0, dash) : code);
        String name = row == null ? "" : " " + row.optString("name");
        if (dash > 0 && row != null) {
            name = "";
            JSONArray cells = row.optJSONArray("cells");
            for (int i = 0; cells != null && i < cells.length(); i++) {
                JSONObject cell = cells.optJSONObject(i);
                if (cell.optString("cell").equals(code.substring(dash + 1))) name = " " + cell.optString("label");
            }
        }
        return code + name + (auto ? " · сам выберу" : "");
    }

    // ---- connection

    boolean paired() {
        return !prefs.getString("token", "").isEmpty();
    }

    Link link() throws IOException {
        return new Link(prefs.getString("host", ""), prefs.getInt("port", 8443), prefs.getString("pin", ""),
            prefs.getString("token", ""));
    }

    void connect(Link link, String token) {
        prefs.edit().putString("host", link.host).putInt("port", link.port).putString("pin", link.pin)
            .putString("token", token).putInt("rev", 0).putInt("stock", -1).apply();
        refresh();
    }

    void disconnect() {
        prefs.edit().remove("token").putInt("rev", 0).putInt("stock", -1).apply();
        refresh();
    }

    void refresh() {
        if (changed != null) changed.run();
    }
}
