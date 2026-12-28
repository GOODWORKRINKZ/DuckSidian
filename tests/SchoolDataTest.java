package org.ducksidian.school;

import java.nio.charset.StandardCharsets;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

/** JVM smoke test with Android's org.json. Use synthetic data only. */
public class SchoolDataTest {
    private static void check(boolean ok) {
        if (!ok) throw new AssertionError();
    }

    public static void main(String[] args) throws Exception {
        check(SchoolData.allowed("https://www.gosuslugi.ru/school/feed", true));
        check(SchoolData.allowed("https://esia.gosuslugi.ru/login", false));
        check(!SchoolData.allowed("https://esia.gosuslugi.ru/login", true));
        check(!SchoolData.allowed("https://www.gosuslugi.ru/school/../login", true));
        for (String url : new String[] {"http://www.gosuslugi.ru/school/feed",
                "https://www.gosuslugi.ru.example.org/school/feed","https://www.gosuslugi.ru@localhost/school/feed",
                "https://www.gosuslugi.ru:444/school/feed", "file:///school/feed", "javascript:void(0)"}) {
            check(!SchoolData.allowed(url, true) && !SchoolData.allowed(url, false));
        }
        JSONArray blocks = new JSONArray();
        for (int i = 1; i <= 2; i++) {
            String id = "ds:" + String.format("%064x", i);
            JSONObject row = new JSONObject().put("mark_date","2026-12-10").put("mark_value1","4")
                    .put("id",id).put("send_datetime","").put("active",true)
                    .put("subject_name","Алгебра").put("teacher_id","secret");
            blocks.put(new JSONObject().put("student_id",id).put("ds_label","Тест")
                    .put("obj_type","student_marks").put("data",new JSONArray().put(row)));
        }
        SchoolData result = new SchoolData(blocks);
        String saved = new String(result.bytes, StandardCharsets.UTF_8);
        check(!saved.contains("secret") && new JSONArray(saved).length() == 2);
        blocks.getJSONObject(0).put("student_id","raw-id");
        try {
            new SchoolData(blocks);
            throw new AssertionError("Raw id was not rejected");
        } catch (JSONException expected) {}
        System.out.println("Origins, fields, two profiles and ID validation passed");
    }
}
