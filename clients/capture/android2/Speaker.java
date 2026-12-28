package org.ducksidian.capture2;

import android.content.Context;
import android.speech.tts.TextToSpeech;
import java.util.Locale;

/** Says the address aloud, so that both hands and eyes stay with the things. */
final class Speaker {
    private static final String[] LETTERS = {"А", "Бэ", "Цэ", "Дэ", "Е", "Эф", "Гэ", "Аш", "И", "Йот", "Ка", "Эль", "Эм",
        "Эн", "О", "Пэ", "Ку", "Эр", "Эс", "Тэ", "У", "Вэ", "Дубль вэ", "Икс", "Игрек", "Зэт"};
    private TextToSpeech engine;
    private boolean ready;

    Speaker(Context context) {
        engine = new TextToSpeech(context.getApplicationContext(), status -> {
            if (status != TextToSpeech.SUCCESS || engine == null) return;
            ready = engine.setLanguage(new Locale("ru", "RU")) >= TextToSpeech.LANG_AVAILABLE;
            engine.setSpeechRate(1.12f);
        });
    }

    boolean ready() {
        return ready;
    }

    static String phrase(Shot shot) {
        if (shot.cards.size() > 1) return "Записал, " + shot.cards.size() + " позиций";
        if (shot.cards.isEmpty()) return "Кадр не записан, посмотри на экран";
        Shot.Card card = shot.cards.get(0);
        int dash = card.place.lastIndexOf('-');
        if (dash < 0) return card.name + (shot.target.startsWith(Store.AUTO) ? ". В коробку, " + card.label : "");
        String cell = card.place.substring(dash + 1);
        int letter = cell.charAt(0) - 'A';
        String spoken = letter >= 0 && letter < LETTERS.length ? LETTERS[letter] + " " + cell.substring(1) : cell;
        return spoken + ". " + card.label + ". " + card.name;
    }

    void say(String text) {
        if (ready) engine.speak(text, TextToSpeech.QUEUE_FLUSH, null, "duck");
    }

    void quiet() {
        if (ready) engine.stop();
    }

    void close() {
        TextToSpeech old = engine;
        engine = null;
        ready = false;
        if (old != null) old.shutdown();
    }
}
