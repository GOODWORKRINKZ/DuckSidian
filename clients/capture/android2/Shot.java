package org.ducksidian.capture2;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;
import java.util.ArrayList;
import java.util.List;

/** One press of the shutter. The photo stays on the phone until the bot has it. */
final class Shot {
    static final String NEW = "new", QUEUED = "queued", DONE = "done", FAILED = "failed", REFUSED = "refused";

    /** One entry in the list of things, as the bot sees it now. */
    static final class Card {
        String code = "", name = "", category = "", kind = "item", notes = "", doubt = "", place = "", label = "", twin = "";
        int qty = 1, merged;
        boolean fresh, gone;
        int[] box;

        static Card read(JSONObject j) {
            Card c = new Card();
            c.code = j.optString("code");
            c.name = j.optString("name");
            c.category = j.optString("category");
            c.kind = j.optString("kind", "item");
            c.notes = j.optString("notes");
            c.doubt = j.optString("doubt");
            c.place = j.optString("place");
            c.label = j.optString("label");
            c.twin = j.optString("twin");
            c.qty = j.optInt("qty", 1);
            c.merged = j.optInt("merged");
            c.fresh = j.optBoolean("new");
            c.gone = j.optBoolean("gone");
            JSONArray area = j.optJSONArray("box");
            if (area != null && area.length() == 4) {
                c.box = new int[]{area.optInt(0), area.optInt(1), area.optInt(2), area.optInt(3)};
            }
            return c;
        }

        /** «A3» for an organizer cell, the whole code for a box. */
        String shortPlace() {
            return place.substring(place.lastIndexOf('-') + 1);
        }
    }

    final String id;
    final long time;
    String target = "", status = NEW, words = "", problem = "";
    boolean spread, sound, photo;
    JSONArray raw = new JSONArray();
    List<Card> cards = new ArrayList<>();
    // Only for the current process.
    boolean recording, sending;
    int tries;
    long next;

    Shot(String id, long time) {
        this.id = id;
        this.time = time;
    }

    static Shot read(JSONObject j) throws JSONException {
        Shot s = new Shot(j.getString("id"), j.getLong("time"));
        s.target = j.optString("target");
        s.status = j.optString("status", NEW);
        s.words = j.optString("words");
        s.problem = j.optString("problem");
        s.spread = j.optBoolean("spread");
        s.sound = j.optBoolean("sound");
        s.photo = j.optBoolean("photo");
        s.cards(j.optJSONArray("cards"));
        return s;
    }

    JSONObject json() {
        try {
            return new JSONObject().put("id", id).put("time", time).put("target", target).put("status", status)
                .put("words", words).put("problem", problem).put("spread", spread).put("sound", sound)
                .put("photo", photo).put("cards", raw);
        } catch (JSONException impossible) {
            throw new IllegalStateException(impossible);
        }
    }

    void cards(JSONArray rows) {
        raw = rows == null ? new JSONArray() : rows;
        cards = new ArrayList<>();
        for (int i = 0; i < raw.length(); i++) {
            JSONObject row = raw.optJSONObject(i);
            if (row != null) cards.add(Card.read(row));
        }
    }

    boolean waiting() {
        return status.equals(NEW) || status.equals(QUEUED);
    }

    boolean ready() {
        return status.equals(NEW) && photo && !recording && !sending;
    }

    boolean doubtful() {
        if (status.equals(FAILED) || status.equals(REFUSED)) return true;
        for (Card c : cards) if (!c.gone && !c.doubt.isEmpty()) return true;
        return false;
    }
}
