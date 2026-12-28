package org.ducksidian.capture2;

import android.graphics.Bitmap;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import java.util.UUID;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

/** The way around: frames as files for Telegram. Sending a frame twice is safe, the bot knows its number. */
final class Pack {
    private static final int LIMIT = 18_000_000, ROWS = 25;

    static List<File> write(Store store, List<Shot> shots) throws IOException {
        File[] old = store.exports.listFiles();
        if (old != null) for (File file : old) file.delete();
        List<File> parts = new ArrayList<>();
        String name = "duck-capture-" + UUID.randomUUID().toString().substring(0, 8) + "-";
        int position = 0;
        while (position < shots.size()) {
            JSONArray rows = new JSONArray();
            File part = new File(store.exports, name + (parts.size() + 1) + ".zip");
            long size = 0;
            try (ZipOutputStream zip = new ZipOutputStream(new FileOutputStream(part))) {
                zip.setLevel(1);
                while (position < shots.size() && rows.length() < ROWS) {
                    Shot shot = shots.get(position);
                    Bitmap bitmap = Store.picture(store.photo(shot), 2048);
                    if (bitmap == null) {
                        position++;
                        continue;
                    }
                    byte[] photo = Store.jpeg(bitmap, 86);
                    byte[] sound = shot.sound ? Files.readAllBytes(store.sound(shot).toPath()) : new byte[0];
                    if (rows.length() > 0 && size + photo.length + sound.length > LIMIT) break;
                    size += photo.length + sound.length;
                    put(zip, shot.id + ".jpg", photo);
                    if (sound.length > 0) put(zip, shot.id + ".wav", sound);
                    rows.put(new JSONObject().put("id", shot.id).put("target", shot.target).put("words", shot.words)
                        .put("spread", shot.spread));
                    position++;
                }
                put(zip, "manifest.json", new JSONObject().put("format", "duck-capture/2").put("items", rows)
                    .toString().getBytes(StandardCharsets.UTF_8));
            } catch (JSONException impossible) {
                throw new IOException(impossible);
            }
            if (rows.length() > 0) parts.add(part);
            else part.delete();
        }
        return parts;
    }

    private static void put(ZipOutputStream zip, String name, byte[] data) throws IOException {
        zip.putNextEntry(new ZipEntry(name));
        zip.write(data);
        zip.closeEntry();
    }
}
