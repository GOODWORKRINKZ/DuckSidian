"""Build the signed Duck Capture APK from the SDK and JDK."""
import argparse
import hashlib
import urllib.request
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile


HERE = Path(__file__).resolve().parent


def opencv(cache, work, abis):
    cache.mkdir(parents=True, exist_ok=True)
    inputs = {
        "opencv-4.12.0.aar": (
            "https://repo.maven.apache.org/maven2/org/opencv/opencv/4.12.0/opencv-4.12.0.aar",
            "f71846a313388d9da667a59be1e921669fcf792d1ba264b3898253ca789bc3f0"),
        "LICENSE-APACHE.txt": ("https://www.apache.org/licenses/LICENSE-2.0.txt",
                               "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"),
    }
    for name, (url, digest) in inputs.items():
        path = cache / name
        if not path.exists():
            urllib.request.urlretrieve(url, path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected digest for {name}")
    jar = work / "opencv.jar"
    native = {}
    with zipfile.ZipFile(cache / "opencv-4.12.0.aar") as aar:
        jar.write_bytes(aar.read("classes.jar"))
        for abi in abis:
            for lib in ("libc++_shared.so", "libopencv_java4.so"):
                native[f"lib/{abi}/{lib}"] = aar.read(f"jni/{abi}/{lib}")
    native["assets/LICENSE-APACHE.txt"] = (cache / "LICENSE-APACHE.txt").read_bytes()
    native["assets/NOTICE.txt"] = b"OpenCV 4.12.0, OpenCV Team, Apache License 2.0. https://opencv.org/"
    return jar, native


def build():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--deps", type=Path, default=HERE.parents[2] / ".pytest_cache/capture-deps")
    parser.add_argument("--x86", action="store_true", help="Build for Intel emulators instead of ARM phones")
    parser.add_argument("--jdk", type=Path, required=True)
    parser.add_argument("--keystore", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("CAPTURE_SIGN_PASS"):
        parser.error("Provide the PKCS12 password via CAPTURE_SIGN_PASS.")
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
            env.pop("CAPTURE_SIGN_PASS", None)
        subprocess.run([str(x) for x in cmd], check=True, env=env)

    if not store.is_file():
        store.parent.mkdir(parents=True, exist_ok=True)
        call(jdk / ("keytool" + ext), "-genkeypair", "-alias", "duckcapture", "-storetype", "PKCS12",
             "-storepass:env", "CAPTURE_SIGN_PASS", "-keystore", store, "-keyalg", "RSA", "-keysize", 3072,
             "-validity", "10000", "-dname", "CN=DuckSidian Capture Local", "-noprompt", signing=True)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        classes = root / "classes"
        classes.mkdir()
        abis = ["x86_64", "x86"] if args.x86 else ["arm64-v8a", "armeabi-v7a"]
        jar, native = opencv(args.deps, root, abis)
        call(aapt, "compile", "--dir", HERE / "res", "-o", root / "res.zip")
        call(aapt, "link", "-o", root / "raw.apk", "-I", android, "--manifest", HERE / "AndroidManifest.xml",
             root / "res.zip")
        call(jdk / ("javac" + ext), "-encoding", "UTF-8", "--release", "8", "-classpath",
             os.pathsep.join(map(str, (android, jar))), "-g:none", "-d", classes, *sorted(HERE.glob("*.java")))
        call(java, "-cp", tools / "lib/d8.jar", "com.android.tools.r8.D8", "--release", "--min-api", 26,
             "--lib", android, "--output", root, jar, *sorted(classes.rglob("*.class")))
        with zipfile.ZipFile(root / "raw.apk", "a", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.write(root / "classes.dex", "classes.dex")
            for name, payload in native.items():
                archive.writestr(name, payload)
        call(tools / ("zipalign" + ext), "-p", "4", root / "raw.apk", root / "aligned.apk")
        signer = tools / "lib/apksigner.jar"
        call(java, "-jar", signer, "sign", "--ks", store, "--ks-pass", "env:CAPTURE_SIGN_PASS",
             "--v4-signing-enabled", "false", "--out", root / "signed.apk", root / "aligned.apk", signing=True)
        call(java, "-jar", signer, "verify", "--verbose", "--print-certs", root / "signed.apk")
        call(aapt, "dump", "permissions", root / "signed.apk")
        shutil.copyfile(root / "signed.apk", out)


if __name__ == "__main__":
    build()
