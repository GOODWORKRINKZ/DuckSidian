package org.ducksidian.school;

import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.regex.Pattern;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

/** Нативная граница экспорта. Не сохраняем произвольные поля или исходные ID. */
final class SchoolData {
    static final int LIMIT = 8 * 1024 * 1024;
    private static final Pattern ID = Pattern.compile("ds:[a-f0-9]{64}");
    private static final String[] MARK = {"mark_date","mark_value1","work_name","scale_code"};
    private static final String[] LESSON = {"start_datetime","theme","skip_date","type_description"};
    private static final String[] TASK = {"homework_text","due_date","status"};
    final byte[] bytes;
    final String summary;

    static boolean allowed(String url, boolean schoolOnly) {
        if (url == null || url.indexOf('\\') >= 0) return false;
        try {
            URI u = URI.create(url);
            String host = u.getHost();
            if (!"https".equals(u.getScheme()) || host == null || u.getRawUserInfo() != null
                    || (u.getPort() != -1 && u.getPort() != 443)) return false;
            if (!schoolOnly) return host.equals("gosuslugi.ru") || host.endsWith(".gosuslugi.ru");
            return host.equals("www.gosuslugi.ru") && u.getRawPath().startsWith("/school/")
                && u.normalize().getRawPath().startsWith("/school/");
        } catch (IllegalArgumentException ex) { return false; }
    }

    private static String text(JSONObject obj, String key, int limit) throws JSONException {
        Object value = obj.get(key);
        if (!(value instanceof String) || ((String) value).length() > limit) throw new JSONException("field");
        return (String) value;
    }

    private static String id(JSONObject obj, String key) throws JSONException {
        String value = text(obj, key, 67);
        if (!ID.matcher(value).matches()) throw new JSONException("id");
        return value;
    }

    SchoolData(JSONArray blocks) throws JSONException {
        Map<String,int[]> counts = new LinkedHashMap<>();
        Map<String,String> labels = new LinkedHashMap<>();
        JSONArray out = new JSONArray();
        for (int i = 0; i < blocks.length(); i++) {
            JSONObject block = blocks.getJSONObject(i);
            String student = id(block, "student_id");
            String label = text(block, "ds_label", 32);
            String type = block.getString("obj_type");
            int kind;
            String[] keys;
            switch (type) {
                case "student_marks": kind = 0; keys = MARK; break;
                case "student_lessons": kind = 1; keys = LESSON; break;
                case "student_homeworks": kind = 2; keys = TASK; break;
                default: throw new JSONException("block");
            }
            if (label.trim().isEmpty() || label.contains("\n")) throw new JSONException("name");
            labels.put(student, label);
            if (!counts.containsKey(student)) counts.put(student, new int[3]);
            JSONArray rows = block.getJSONArray("data");
            if (rows.length() == 0) throw new JSONException("empty");
            counts.get(student)[kind] += rows.length();
            JSONArray safe = new JSONArray();
            for (int j = 0; j < rows.length(); j++) {
                JSONObject row = rows.getJSONObject(j);
                JSONObject clean = new JSONObject().put("subject_name", text(row, "subject_name", 120));
                if (kind != 2) {
                    clean.put("id", id(row, "id")).put("active", row.getBoolean("active"))
                         .put("send_datetime", text(row, "send_datetime", 120));
                }
                for (String key : keys) {
                    if (row.has(key)) clean.put(key, text(row, key, key.equals("homework_text") ? 1500 : 300));
                }
                if (!clean.has(keys[0]) || !clean.has(keys[1])) throw new JSONException("record");
                safe.put(clean);
            }
            out.put(new JSONObject().put("student_id", student).put("ds_label", label)
                    .put("obj_type", type).put("data", safe));
        }
        StringBuilder lines = new StringBuilder();
        for (Map.Entry<String,int[]> item : counts.entrySet()) {
            int[] n = item.getValue();
            if (n[0] + n[1] == 0) throw new JSONException("missing diary");
            lines.append(labels.get(item.getKey())).append("\nОценок ").append(n[0])
                 .append(" · уроков ").append(n[1]).append(" · ДЗ ").append(n[2]).append("\n\n");
        }
        summary = lines.toString();
        bytes = out.toString().getBytes(StandardCharsets.UTF_8);
        if (counts.isEmpty() || bytes.length > LIMIT) throw new JSONException("size");
    }
}
