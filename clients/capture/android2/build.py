"""Build the signed Duck Capture 2 APK from the Android SDK and a JDK. No Gradle, no dependencies."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent


def build():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--jdk", type=Path, required=True)
    parser.add_argument("--keystore", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("CAPTURE_SIGN_PASS"):
        parser.error("Provide the PKCS12 password via CAPTURE_SIGN_PASS.")
    store, out = args.keystore.resolve(), args.output.resolve()
    if store.is_relative_to(HERE.parents[2]):
        parser.error("Keep the keystore outside the source tree.")
    sdk, jdk = args.sdk.resolve(), args.jdk.resolve() / "bin"
    tools, android = sdk / "build-tools/35.0.0", sdk / "platforms/android-35/android.jar"
    ext = ".exe" if os.name == "nt" else ""

    def call(*command, signing=False):
        env = os.environ.copy()
        if not signing:
            env.pop("CAPTURE_SIGN_PASS", None)
        subprocess.run([str(part) for part in command], check=True, env=env)

    if not store.is_file():
        store.parent.mkdir(parents=True, exist_ok=True)
        call(jdk / f"keytool{ext}", "-genkeypair", "-alias", "duckcapture", "-storetype", "PKCS12",
             "-storepass:env", "CAPTURE_SIGN_PASS", "-keystore", store, "-keyalg", "RSA", "-keysize", 3072,
             "-validity", "10000", "-dname", "CN=DuckSidian Capture 2", "-noprompt", signing=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        classes = root / "classes"
        classes.mkdir()
        call(tools / f"aapt2{ext}", "compile", "--dir", HERE / "res", "-o", root / "res.zip")
        call(tools / f"aapt2{ext}", "link", "-o", root / "raw.apk", "-I", android,
             "--manifest", HERE / "AndroidManifest.xml", root / "res.zip")
        call(jdk / f"javac{ext}", "-encoding", "UTF-8", "--release", "8", "-Xlint:-options", "-classpath", android,
             "-g:none", "-d", classes, *sorted(HERE.glob("*.java")))
        call(jdk / f"java{ext}", "-cp", tools / "lib/d8.jar", "com.android.tools.r8.D8", "--release", "--min-api", 26,
             "--lib", android, "--output", root, *sorted(classes.rglob("*.class")))
        with zipfile.ZipFile(root / "raw.apk", "a", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.write(root / "classes.dex", "classes.dex")
        call(tools / f"zipalign{ext}", "-p", "4", root / "raw.apk", root / "aligned.apk")
        call(jdk / f"java{ext}", "-jar", tools / "lib/apksigner.jar", "sign", "--ks", store,
             "--ks-pass", "env:CAPTURE_SIGN_PASS", "--v4-signing-enabled", "false",
             "--out", root / "signed.apk", root / "aligned.apk", signing=True)
        call(jdk / f"java{ext}", "-jar", tools / "lib/apksigner.jar", "verify", "--print-certs", root / "signed.apk")
        shutil.copyfile(root / "signed.apk", out)
    print("SHA-256", hashlib.sha256(out.read_bytes()).hexdigest(), out.stat().st_size, "bytes")


if __name__ == "__main__":
    build()
