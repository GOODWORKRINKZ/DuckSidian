// Run with Node and terser@5.44.1 available to require(). No Node dependency at bot runtime.
const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");
const {minify} = require("terser");
const dir = path.join(__dirname, "..", "bot", "school");
const source = fs.readFileSync(path.join(dir, "android.js"), "utf8").replace(/\r\n/g, "\n");
const digest = crypto.createHash("sha256").update(source).digest("hex");
minify("void " + source.trim() + "();", {
    ecma:2020, compress:{passes:2,side_effects:false}, mangle:true, format:{comments:false}
}).then(({code}) => {
    if (!code.startsWith("void(") || !code.endsWith(")();") || /[%#\r\n]/.test(code)) throw Error("Unsafe URL");
    fs.writeFileSync(path.join(dir, "android.min.js"), "// Source SHA256 " + digest + "\n" + code + "\n");
});
