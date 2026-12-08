import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";
import ts from "typescript";

const appearanceSource = ts.transpileModule(readFileSync(new URL("./appearance.ts", import.meta.url), "utf8"), {
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
}).outputText;

function load(globals = {}) {
  const source = appearanceSource;
  const exports = {};
  runInNewContext(source, {
    exports,
    require: (name) => {
      assert.equal(name, "react");
      return { useEffect() {}, useState: (init) => [typeof init === "function" ? init() : init, () => {}] };
    },
    ...globals,
  });
  return exports;
}

function fakeRoot() {
  return { dataset: {}, style: {} };
}

test("parseAppearance keeps known choices and falls back to the defaults", () => {
  const appearance = load();
  assert.deepEqual({ ...appearance.parseAppearance(null) }, {
    theme: "system",
    textSize: "default",
    reduceMotion: false,
    workSteps: "shown",
  });
  assert.deepEqual(
    { ...appearance.parseAppearance('{"theme":"light","textSize":"larger","reduceMotion":true,"workSteps":"collapsed","sidebarTasks":"always"}') },
    { theme: "light", textSize: "larger", reduceMotion: true, workSteps: "collapsed" },
  );
  assert.deepEqual(
    { ...appearance.parseAppearance('{"theme":"neon","textSize":99,"reduceMotion":"yes"}') },
    { theme: "system", textSize: "default", reduceMotion: false, workSteps: "shown" },
  );
  assert.equal(appearance.parseAppearance("not json").theme, "system");
  assert.equal(appearance.parseAppearance("[1,2]").textSize, "default");
});

test("Match computer follows the computer's light or dark setting", () => {
  const appearance = load();
  assert.equal(appearance.resolvedTheme("system", true), "light");
  assert.equal(appearance.resolvedTheme("system", false), "dark");
  assert.equal(appearance.resolvedTheme("light", false), "light");
  assert.equal(appearance.resolvedTheme("dark", true), "dark");
});

test("applyAppearance puts the theme, text size and motion on the page root", () => {
  const appearance = load({ matchMedia: () => ({ matches: false }) });
  const root = fakeRoot();
  appearance.applyAppearance({ theme: "light", textSize: "large", reduceMotion: true, workSteps: "shown" }, root);
  assert.deepEqual({ ...root.dataset }, { theme: "light", textSize: "large", motion: "reduced" });
  assert.equal(root.style.colorScheme, "light");

  appearance.applyAppearance({ theme: "system", textSize: "default", reduceMotion: false, workSteps: "shown" }, root);
  assert.deepEqual({ ...root.dataset }, { theme: "dark" });
  assert.equal(root.style.colorScheme, "dark");
});

test("readAppearance survives storage that throws", () => {
  const appearance = load({
    localStorage: { getItem() { throw new Error("blocked"); } },
  });
  assert.equal(appearance.readAppearance().theme, "system");
});
