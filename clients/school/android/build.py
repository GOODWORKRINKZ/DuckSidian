"""Build a signed APK with Android SDK 35. No Gradle, remote libraries or signing data in the APK."""
import argparse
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
    if not os.environ.get("SCHOOL_SIGN_PASS"):
        parser.error("Provide the PKCS12 password via SCHOOL_SIGN_PASS.")
    store = args.keystore.resolve()
    out = args.output.resolve()
    sdk = args.sdk.resolve()
    jdk = args.jdk.resolve() / "bin"
    tools = sdk / "build-tools/35.0.0"
    android = sdk / "platforms/android-35/android.jar"
    if store.is_relative_to(HERE.parents[2]):
        parser.error("Keep the keystore outside the source tree.")
    out.parent.mkdir(parents=True, exist_ok=True)
    ext = ".exe" if os.name == "nt" else ""
    java = jdk / ("java" + ext)
    aapt = tools / ("aapt2" + ext)

    def call(*cmd, signing=False):
        env = os.environ.copy()
        if not signing:
            env.pop("SCHOOL_SIGN_PASS", None)
        subprocess.run([str(x) for x in cmd], check=True, env=env)

    if not store.is_file():
        store.parent.mkdir(parents=True, exist_ok=True)
        call(jdk / ("keytool" + ext), "-genkeypair", "-alias", "duckschool", "-storetype", "PKCS12",
             "-storepass:env", "SCHOOL_SIGN_PASS", "-keystore", store, "-keyalg", "RSA", "-keysize", 3072,
             "-validity", "10000", "-dname", "CN=DuckSidian School Local", "-noprompt", signing=True)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        assets, classes = root / "assets", root / "classes"
        assets.mkdir()
        classes.mkdir()
        shutil.copyfile(HERE.parents[2] / "bot/school/android.js", assets / "collector.js")
        shutil.copyfile(HERE / "session.js", assets / "session.js")
        call(aapt, "compile", "--dir", HERE / "res", "-o", root / "res.zip")
        call(aapt, "link", "-o", root / "raw.apk", "-I", android, "--manifest", HERE / "AndroidManifest.xml",
             "-A", assets, root / "res.zip")
        call(jdk / ("javac" + ext), "-encoding", "UTF-8", "--release", "8", "-classpath",
             android, "-g:none", "-d", classes, *sorted(HERE.glob("*.java")))
        call(java, "-cp", tools / "lib/d8.jar", "com.android.tools.r8.D8", "--release", "--min-api", 26,
             "--lib", android, "--output", root, *sorted(classes.rglob("*.class")))
        with zipfile.ZipFile(root / "raw.apk", "a", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.write(root / "classes.dex", "classes.dex")
        call(tools / ("zipalign" + ext), "-p", "4", root / "raw.apk", root / "aligned.apk")
        signer = tools / "lib/apksigner.jar"
        call(java, "-jar", signer, "sign", "--ks", store, "--ks-pass", "env:SCHOOL_SIGN_PASS",
             "--v4-signing-enabled", "false", "--out", root / "signed.apk", root / "aligned.apk", signing=True)
        call(java, "-jar", signer, "verify", "--verbose", "--print-certs", root / "signed.apk")
        call(aapt, "dump", "permissions", root / "signed.apk")
        shutil.copyfile(root / "signed.apk", out)


if __name__ == "__main__":
    build()
