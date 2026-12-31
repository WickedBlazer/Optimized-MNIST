// Optional browser check. Run with Playwright and Chromium on the local machine.
const { chromium } = require("playwright");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const assert = require("node:assert/strict");

async function check() {
  const html = readFileSync(join(__dirname, "guide.html"), "utf8");
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM });
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("request", (r) => errors.push("Unexpected network request " + r.url()));
    await page.setContent(html);
    const read = (id) => page.locator("#" + id).innerText();
    const choose = async (id, i) =>
      page
        .locator("#" + id + " button")
        .nth(i)
        .click();
    assert.equal(await read("afterlabel"), "Model reads 7");
    for (let i = 0; i < 3; i++) {
      await choose("step", i);
      assert.equal(await read("afterlabel"), "Model reads " + [3, 3, 7][i]);
    }
    for (let i = 0; i < 4; i++) {
      await choose("isolate", i);
      assert.equal(await read("hywinner"), String([7, 3, 7, 3][i]));
    }
    assert.equal(await page.locator("#groups tbody tr").count(), 18);
    await choose("view", 1);
    assert.equal(await read("delta0"), "+10.64");
    assert.equal(await read("delta1"), "+8.78");
    assert.equal(await read("delta2"), "−1.79");
    await choose("quick", 3);
    assert.equal(await read("probeName"), "all 54 slots");
    await choose("quick", 1);
    assert.equal(await read("probeName"), "the triple &zw");
    await choose("jump", 0);
    assert.equal(await read("readout"), "Model reads 7");
    await page.locator("#mute").click();
    assert.equal(await read("readout"), "Model reads 3");
    await choose("jump", 1);
    assert.match(await read("ledger"), /−61\.41/);
    await page.locator("#image").selectOption({ index: 3 });
    assert.match(await read("ledger"), /−43\.78/);
    await page.locator("#stroke1").focus();
    await page.keyboard.press("ArrowRight");
    assert.match(await read("at"), /column 14/);
    // Exercise all 54 single-slot displays with different rivals. Also check
    // the displayed winner against the cost table after every mute action.
    await page.evaluate(() => {
      const $ = (id) => document.getElementById(id);
      const buttons = [...$("key").querySelectorAll("button")];
      for (const [i, button] of buttons.entries()) {
        $("image").selectedIndex = i % 4;
        $("first").selectedIndex = i % 10;
        $("second").selectedIndex = (i + 3) % 10;
        button.click();
        if ($("probeRange").textContent !== "SLOT " + (i + 1)) throw new Error("Slot missing " + i);
        $("mute").click();
        const z = examples[i % 4],
          q = z.scores.map((v, k) => v - W[i][k] * z.f[i]);
        if ($("scores").querySelector(".won b").textContent !== String(winner(q)))
          throw new Error("Mute failed " + i);
        if ($("probe").textContent.includes("NaN")) throw new Error("Non-numeric result");
      }
    });
    await choose("scope", 2);
    await page.locator("#mute").click();
    assert.match(await read("readout"), /Tie/);
    await choose("jump", 3);
    assert.match(await read("traces"), /sum to 0.0000/);
    await page.locator("details").evaluateAll((all) => all.forEach((d) => (d.open = true)));
    for (const width of [320, 390, 768, 1220, 1440]) {
      await page.setViewportSize({ width, height: 900 });
      assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
    }
    assert.deepEqual(errors, []);
    console.log("54 slots, hybrid controls, stroke probes and five widths passed.");
  } finally {
    await browser.close();
  }
}
check().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
