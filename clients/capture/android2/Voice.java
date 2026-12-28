package org.ducksidian.capture2;

import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.os.SystemClock;
import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;

/** Records while the button is held. The result is a ready WAV file. */
final class Voice {
    interface Done {
        /** true when there is something to listen to. Called on the recording thread. */
        void recorded(boolean useful);
    }

    private static final int RATE = 16000, LONGEST = RATE * 2 * 110;
    private final File file;
    private final AudioRecord mic;
    private final Done done;
    final long start = SystemClock.elapsedRealtime();
    volatile int level;
    private volatile boolean ended, dropped;

    Voice(File file, Done done) throws IOException {
        this.file = file;
        this.done = done;
        int min = AudioRecord.getMinBufferSize(RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT);
        if (min <= 0) throw new IOException();
        AudioRecord active = null;
        try {
            active = new AudioRecord(MediaRecorder.AudioSource.MIC, RATE, AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT, Math.max(8192, min * 2));
            if (active.getState() != AudioRecord.STATE_INITIALIZED) throw new IOException();
            active.startRecording();
            if (active.getRecordingState() != AudioRecord.RECORDSTATE_RECORDING) throw new IOException();
        } catch (IOException | RuntimeException e) {
            if (active != null) active.release();
            throw e instanceof IOException ? (IOException) e : new IOException(e);
        }
        mic = active;
        new Thread(this::read, "Duck microphone").start();
    }

    private static byte[] header(int size) {
        return ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
            .put("RIFF".getBytes(StandardCharsets.US_ASCII)).putInt(size + 36)
            .put("WAVEfmt ".getBytes(StandardCharsets.US_ASCII)).putInt(16).putShort((short) 1).putShort((short) 1)
            .putInt(RATE).putInt(RATE * 2).putShort((short) 2).putShort((short) 16)
            .put("data".getBytes(StandardCharsets.US_ASCII)).putInt(size).array();
    }

    private void read() {
        byte[] buffer = new byte[1280];
        int size = 0, loudest = 0;
        boolean fine = true;
        try (RandomAccessFile out = new RandomAccessFile(file, "rw")) {
            out.setLength(0);
            out.write(header(0));
            while (!ended && size < LONGEST) {
                int n = mic.read(buffer, 0, buffer.length, AudioRecord.READ_BLOCKING);
                if (n <= 0) {
                    fine = ended;
                    break;
                }
                int max = 0;
                for (int i = 1; i < n; i += 2) max = Math.max(max, Math.abs((buffer[i] << 8) | (buffer[i - 1] & 255)));
                level = Math.max(max, level * 3 / 4);
                loudest = Math.max(loudest, max);
                out.write(buffer, 0, n);
                size += n;
            }
            out.seek(0);
            out.write(header(size));
        } catch (IOException | RuntimeException e) {
            fine = false;
        } finally {
            mic.release();
        }
        // A short tap is just a photo. Silence is not worth a paid request.
        boolean useful = fine && !dropped && size >= RATE * 2 * 45 / 100 && loudest > 350;
        if (!useful) file.delete();
        done.recorded(useful);
    }

    void stop() {
        if (ended) return;
        ended = true;
        try {
            mic.stop();
        } catch (IllegalStateException ignored) {
            // Released after an error.
        }
    }

    void drop() {
        dropped = true;
        stop();
    }
}
