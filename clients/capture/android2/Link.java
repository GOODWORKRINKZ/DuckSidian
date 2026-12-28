package org.ducksidian.capture2;

import android.content.Context;
import android.net.ConnectivityManager;
import android.net.Network;
import android.net.NetworkCapabilities;
import android.util.Base64;
import org.json.JSONException;
import org.json.JSONObject;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.Inet4Address;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.NetworkInterface;
import java.net.Socket;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.security.GeneralSecurityException;
import java.security.MessageDigest;
import java.security.cert.CertificateException;
import java.security.cert.X509Certificate;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import javax.net.ssl.HttpsURLConnection;
import javax.net.ssl.SSLContext;
import javax.net.ssl.SSLSocketFactory;
import javax.net.ssl.TrustManager;
import javax.net.ssl.X509TrustManager;

/** HTTPS to the bot in the home network. The certificate is known from the private chat. */
final class Link {
    /** The bot has answered and explained what is wrong. */
    static final class Refused extends IOException {
        final int code;

        Refused(int code, String text) {
            super(text);
            this.code = code;
        }
    }

    /** Exactly one certificate is accepted, whatever address it is served from. */
    private static final class Pinned implements X509TrustManager {
        private final byte[] pin;

        Pinned(String text) {
            pin = Base64.decode(text, Base64.URL_SAFE | Base64.NO_PADDING);
        }

        public void checkClientTrusted(X509Certificate[] chain, String type) throws CertificateException {
            throw new CertificateException();
        }

        public void checkServerTrusted(X509Certificate[] chain, String type) throws CertificateException {
            try {
                byte[] actual = MessageDigest.getInstance("SHA-256").digest(chain[0].getEncoded());
                if (!MessageDigest.isEqual(actual, pin)) throw new CertificateException("Другой сертификат");
            } catch (GeneralSecurityException | RuntimeException e) {
                throw e instanceof CertificateException ? (CertificateException) e : new CertificateException(e);
            }
        }

        public X509Certificate[] getAcceptedIssuers() {
            return new X509Certificate[0];
        }
    }

    final String host, pin, token;
    final int port;
    private final SSLSocketFactory sockets;
    private static ConnectivityManager networks;

    static void init(Context context) {
        networks = (ConnectivityManager) context.getSystemService(Context.CONNECTIVITY_SERVICE);
    }

    /**
     * Home Wi-Fi even when the phone prefers mobile data or a VPN. A strict VPN forbids this,
     * then null leaves the choice to the system: many of them let the local network through.
     */
    private static Network wifi() {
        if (networks == null) return null;
        try {
            for (Network network : networks.getAllNetworks()) {
                NetworkCapabilities able = networks.getNetworkCapabilities(network);
                if (able == null || !able.hasTransport(NetworkCapabilities.TRANSPORT_WIFI)
                    || able.hasTransport(NetworkCapabilities.TRANSPORT_VPN)) continue;
                try (Socket probe = new Socket()) {
                    network.bindSocket(probe);
                    return network;
                } catch (IOException forbidden) {
                    // The VPN does not let applications go around it.
                }
            }
        } catch (RuntimeException e) {
            return null;
        }
        return null;
    }

    static boolean vpn() {
        if (networks == null) return false;
        NetworkCapabilities able = networks.getNetworkCapabilities(networks.getActiveNetwork());
        return able != null && able.hasTransport(NetworkCapabilities.TRANSPORT_VPN);
    }

    Link(String host, int port, String pin, String token) throws IOException {
        this.host = host;
        this.port = port;
        this.pin = pin;
        this.token = token;
        try {
            SSLContext context = SSLContext.getInstance("TLS");
            context.init(null, new TrustManager[]{new Pinned(pin)}, null);
            sockets = context.getSocketFactory();
        } catch (GeneralSecurityException | IllegalArgumentException e) {
            throw new IOException("Неверный код подключения");
        }
    }

    JSONObject get(String path) throws IOException {
        return answer(open("GET", path, 4000, 20000));
    }

    JSONObject post(String path, JSONObject body) throws IOException {
        HttpsURLConnection connection = open("POST", path, 4000, 30000);
        byte[] bytes = body.toString().getBytes(StandardCharsets.UTF_8);
        connection.setDoOutput(true);
        connection.setRequestProperty("Content-Type", "application/json");
        connection.setFixedLengthStreamingMode(bytes.length);
        try (OutputStream out = connection.getOutputStream()) {
            out.write(bytes);
        }
        return answer(connection);
    }

    /** meta, then an optional photo and an optional recording. */
    JSONObject send(String path, JSONObject meta, File photo, File audio) throws IOException {
        String boundary = "duck" + Long.toHexString(System.nanoTime());
        List<Object> parts = new ArrayList<>();
        parts.add(head(boundary, "meta", null, "application/json"));
        parts.add(meta.toString().getBytes(StandardCharsets.UTF_8));
        if (photo != null) {
            parts.add(head(boundary, "photo", "photo.jpg", "image/jpeg"));
            parts.add(photo);
        }
        if (audio != null) {
            parts.add(head(boundary, "audio", "speech.wav", "audio/wav"));
            parts.add(audio);
        }
        parts.add(("\r\n--" + boundary + "--\r\n").getBytes(StandardCharsets.US_ASCII));
        long total = 0;
        for (Object part : parts) total += part instanceof File ? ((File) part).length() : ((byte[]) part).length;
        HttpsURLConnection connection = open("POST", path, 4000, 45000);
        connection.setDoOutput(true);
        connection.setRequestProperty("Content-Type", "multipart/form-data; boundary=" + boundary);
        connection.setFixedLengthStreamingMode(total);
        byte[] buffer = new byte[65536];
        try (OutputStream out = connection.getOutputStream()) {
            for (Object part : parts) {
                if (part instanceof byte[]) {
                    out.write((byte[]) part);
                    continue;
                }
                try (InputStream in = new FileInputStream((File) part)) {
                    int n;
                    while ((n = in.read(buffer)) != -1) out.write(buffer, 0, n);
                }
            }
        }
        return answer(connection);
    }

    private static byte[] head(String boundary, String name, String file, String type) {
        return ("\r\n--" + boundary + "\r\nContent-Disposition: form-data; name=\"" + name + "\""
            + (file == null ? "" : "; filename=\"" + file + "\"") + "\r\nContent-Type: " + type + "\r\n\r\n")
            .getBytes(StandardCharsets.US_ASCII);
    }

    private HttpsURLConnection open(String method, String path, int connect, int read) throws IOException {
        URL url = new URL("https", host, port, path);
        Network wifi = wifi();
        HttpsURLConnection connection = (HttpsURLConnection) (wifi == null ? url.openConnection() : wifi.openConnection(url));
        connection.setSSLSocketFactory(sockets);
        // The pinned certificate replaces the name check. The address is private and may change.
        connection.setHostnameVerifier((name, session) -> true);
        connection.setInstanceFollowRedirects(false);
        connection.setConnectTimeout(connect);
        connection.setReadTimeout(read);
        connection.setRequestMethod(method);
        if (!token.isEmpty()) connection.setRequestProperty("Authorization", "Bearer " + token);
        return connection;
    }

    private static JSONObject answer(HttpsURLConnection connection) throws IOException {
        int code = connection.getResponseCode();
        ByteArrayOutputStream body = new ByteArrayOutputStream();
        try (InputStream in = code < 400 ? connection.getInputStream() : connection.getErrorStream()) {
            byte[] buffer = new byte[16384];
            int n;
            while (in != null && (n = in.read(buffer)) != -1) {
                if (body.size() + n > 4_000_000) throw new IOException("Слишком длинный ответ");
                body.write(buffer, 0, n);
            }
        }
        JSONObject json;
        try {
            json = new JSONObject(body.toString("UTF-8"));
        } catch (JSONException e) {
            if (code == 200) throw new IOException("Неверный ответ бота");
            json = new JSONObject();
        }
        if (code != 200) throw new Refused(code, json.optString("error", "Ошибка бота " + code));
        return json;
    }

    /** The router may give the computer another address. Look for the same certificate in this /24. */
    Link find() throws IOException {
        byte[] mine = null;
        for (NetworkInterface network : Collections.list(NetworkInterface.getNetworkInterfaces())) {
            if (!network.isUp() || network.isLoopback() || network.isPointToPoint()) continue;
            for (InetAddress address : Collections.list(network.getInetAddresses())) {
                if (address instanceof Inet4Address && address.isSiteLocalAddress()) mine = address.getAddress();
            }
        }
        if (mine == null) throw new IOException("Подключи телефон к домашнему Wi-Fi");
        Network wifi = wifi();
        List<String> open = Collections.synchronizedList(new ArrayList<>());
        ExecutorService pool = Executors.newFixedThreadPool(48);
        for (int last = 1; last < 255; last++) {
            byte[] address = mine.clone();
            address[3] = (byte) last;
            pool.execute(() -> {
                try (Socket socket = new Socket()) {
                    if (wifi != null) wifi.bindSocket(socket);
                    socket.connect(new InetSocketAddress(InetAddress.getByAddress(address), port), 600);
                    open.add(InetAddress.getByAddress(address).getHostAddress());
                } catch (IOException closed) {
                    // Most addresses are empty.
                }
            });
        }
        pool.shutdown();
        try {
            pool.awaitTermination(12, TimeUnit.SECONDS);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
        for (String candidate : new ArrayList<>(open)) {
            Link link = new Link(candidate, port, pin, token);
            try {
                if (link.get("/v2/hello").optInt("duck") == 2) return link;
            } catch (IOException other) {
                // Another device uses the same port.
            }
        }
        throw new IOException("Компьютер с ботом не найден в этой сети");
    }
}
