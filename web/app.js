/* Static page. Presets are loaded from the same folder. No other requests. */
(function () {
  "use strict";

  const engine = globalThis.WillItFit;
  let catalog = { version: 1, presets: [] };
  let presetsLoaded = false;

  function byId(id) {
    return document.getElementById(id);
  }

  function option(value, label) {
    const el = document.createElement("option");
    el.value = value;
    el.textContent = label;
    return el;
  }

  function fillPrecision(select, blankLabel) {
    select.replaceChildren();
    if (blankLabel) select.append(option("", blankLabel));
    for (const id of Object.keys(engine.PRECISIONS)) {
      select.append(option(id, engine.PRECISIONS[id].label));
    }
  }

  function currentKind() {
    const chosen = document.querySelector('input[name="kind"]:checked');
    return chosen ? chosen.value : "llm";
  }

  function selectedPreset() {
    const id = byId("preset").value;
    return catalog.presets.find((preset) => preset.id === id) || null;
  }

  function fillPresetList() {
    const select = byId("preset");
    const previous = select.value;
    const kind = currentKind();
    select.replaceChildren(option("", "Custom numbers"));
    const group = document.createElement("optgroup");
    group.label = kind === "llm" ? "Language models" : "Image and video models";
    for (const preset of catalog.presets) {
      if (preset.kind === kind) group.append(option(preset.id, preset.name));
    }
    select.append(group);
    const stillThere = [...select.options].some((item) => item.value === previous);
    select.value = stillThere ? previous : "";
  }

  function componentRow(name, count, role) {
    const row = document.createElement("div");
    row.className = "component";
    const nameInput = document.createElement("input");
    nameInput.className = "name";
    nameInput.placeholder = "name";
    nameInput.value = name || "";
    nameInput.setAttribute("aria-label", "Component name");
    const countInput = document.createElement("input");
    countInput.className = "count";
    countInput.placeholder = "2.6b";
    countInput.value = count || "";
    countInput.setAttribute("aria-label", "Component parameter count");
    const roleSelect = document.createElement("select");
    roleSelect.className = "role";
    roleSelect.setAttribute("aria-label", "Component role");
    for (const item of [
      ["denoiser", "Denoiser"],
      ["text", "Text encoder"],
      ["vae", "VAE"],
      ["other", "Other"],
    ]) {
      roleSelect.append(option(item[0], item[1]));
    }
    roleSelect.value = role || "denoiser";
    row.append(nameInput, countInput, roleSelect);
    return row;
  }

  function ensureComponentRow() {
    const host = byId("components");
    if (!host.children.length) host.append(componentRow("unet", "860m", "denoiser"));
  }

  function showKind() {
    const diffusion = currentKind() === "diffusion";
    byId("llm-custom").hidden = diffusion;
    byId("diffusion-custom").hidden = !diffusion || Boolean(byId("preset").value);
    byId("llm-precision").hidden = diffusion;
    byId("diffusion-precision").hidden = !diffusion;
    byId("llm-shape").hidden = diffusion;
    byId("diffusion-shape").hidden = !diffusion;
    byId("params").disabled = !diffusion && Boolean(byId("preset").value);
  }

  function showPresetNote() {
    const note = byId("preset-note");
    const preset = selectedPreset();
    note.replaceChildren();
    if (!preset) {
      if (!presetsLoaded) {
        note.textContent = "Preset list did not load. Custom numbers still work. Serve this folder over HTTP so presets.json can be read.";
        return;
      }
      note.textContent = "Custom numbers use the counts you type. Leave the architecture blank and the KV cache falls back to a labelled guess.";
      return;
    }
    if (preset.source && preset.source.startsWith("https://")) {
      const link = document.createElement("a");
      link.href = preset.source;
      link.textContent = preset.name;
      note.append(link);
      note.append(document.createTextNode(". "));
    }
    if (preset.kind === "llm") {
      note.append(document.createTextNode(preset.params_note || ""));
    } else {
      const names = preset.components.map((component) => component.label).join(", ");
      note.append(document.createTextNode("Components: " + names + "."));
      if (preset.defaults) {
        byId("width").value = preset.defaults.width;
        byId("height").value = preset.defaults.height;
        byId("frames").value = preset.defaults.frames;
      }
    }
  }

  function blankToNull(id) {
    const value = byId(id).value.trim();
    return value ? value : null;
  }

  function specFromForm() {
    const kind = currentKind();
    const preset = byId("preset").value || null;
    const spec = {
      kind,
      preset,
      precision: byId("precision").value,
      vram_gib: byId("vram").value,
      ram_gib: byId("ram").value,
      unified: byId("unified").checked,
    };
    if (kind === "llm") {
      if (!preset) spec.params = byId("params").value.trim();
      spec.context = byId("context").value.trim();
      spec.kv_precision = byId("kv-precision").value;
      spec.layers = blankToNull("layers");
      spec.hidden = blankToNull("hidden");
      spec.heads = blankToNull("heads");
      spec.kv_heads = blankToNull("kv-heads");
      spec.head_dim = blankToNull("head-dim");
    } else {
      if (!preset) {
        spec.components = [...byId("components").querySelectorAll(".component")].map((row) => {
          const name = row.querySelector(".name").value.trim();
          const count = row.querySelector(".count").value.trim();
          const role = row.querySelector(".role").value;
          if (!name || !count) return "";
          return name + "=" + count + ":" + role;
        }).filter(Boolean);
      }
      spec.width = byId("width").value;
      spec.height = byId("height").value;
      spec.frames = byId("frames").value;
      if (byId("text-precision").value) spec.text_precision = byId("text-precision").value;
      if (byId("vae-precision").value) spec.vae_precision = byId("vae-precision").value;
      spec.activation_precision = byId("activation-precision").value;
    }
    return spec;
  }

  function swatch(kind, label) {
    const span = document.createElement("span");
    const mark = document.createElement("i");
    mark.className = "swatch " + kind;
    span.append(mark, document.createTextNode(label));
    return span;
  }

  function addMark(host, fraction, label) {
    const clamped = Math.max(0, Math.min(1, fraction));
    const mark = document.createElement("span");
    mark.className = "mark";
    mark.style.left = clamped * 100 + "%";
    if (clamped > 0.75) mark.style.transform = "translateX(-100%)";
    else if (clamped < 0.2) mark.style.transform = "none";
    mark.textContent = label;
    host.append(mark);
  }

  function render(result) {
    const root = byId("result");
    root.replaceChildren();

    const verdict = document.createElement("p");
    verdict.className = "verdict " + result.verdict;
    verdict.textContent = result.verdict_label;
    root.append(verdict);

    const summary = document.createElement("p");
    summary.className = "summary";
    summary.textContent = result.summary;
    root.append(summary);

    const who = document.createElement("p");
    who.className = "note";
    who.textContent = result.name + " · " + result.precision.label;
    if (result.source && result.source.startsWith("https://")) {
      who.append(document.createTextNode(" · "));
      const link = document.createElement("a");
      link.href = result.source;
      link.textContent = "source";
      who.append(link);
    }
    root.append(who);

    const legend = document.createElement("p");
    legend.className = "legend";
    legend.append(
      swatch("weights", "Weights"),
      swatch("cache", "KV cache or activations"),
      swatch("overhead", "Overhead"),
    );
    root.append(legend);

    const pool = result.vram_bytes + result.ram_bytes;
    const scale = Math.max(result.total_bytes, pool, 1);
    const meter = document.createElement("div");
    meter.className = "meter";
    const track = document.createElement("div");
    track.className = "meter-track";
    const bar = document.createElement("div");
    bar.className = "meter-bar";
    for (const item of result.items) {
      const seg = document.createElement("span");
      seg.className = "seg " + item.id;
      seg.style.width = (item.bytes / scale) * 100 + "%";
      bar.append(seg);
    }
    track.append(bar);
    meter.append(track);
    const marks = document.createElement("div");
    marks.className = "marks";
    if (result.unified) addMark(marks, pool / scale, "Unified pool");
    else {
      addMark(marks, result.vram_bytes / scale, "GPU");
      addMark(marks, pool / scale, "GPU + RAM");
    }
    meter.append(marks);
    root.append(meter);

    const table = document.createElement("table");
    const body = document.createElement("tbody");
    for (const item of result.items) {
      body.append(row(item.label, engine.formatGib(item.bytes), item.detail || "", false));
      for (const part of item.parts || []) {
        const extra = part.approximate ? part.precision + ", approximate" : part.precision;
        body.append(row(part.label, engine.formatGib(part.bytes), extra, true));
      }
    }
    body.append(row("Total", engine.formatGib(result.total_bytes), "", false));
    if (result.unified) body.append(row("Unified pool", engine.formatGib(pool), "", false));
    else {
      body.append(row("Usable GPU", engine.formatGib(result.vram_bytes), "", false));
      body.append(row("Usable RAM", engine.formatGib(result.ram_bytes), "", false));
    }
    if (result.verdict === "offload") {
      body.append(row("Spills to RAM", engine.formatGib(result.spill_bytes), "", false));
    }
    if (result.verdict === "wont_fit") {
      body.append(row("Shortfall", engine.formatGib(result.shortfall_bytes), "", false));
    }
    if (result.verdict === "full_gpu") {
      body.append(row("Headroom", engine.formatGib(result.headroom_bytes), "", false));
    }
    table.append(body);
    root.append(table);

    if (result.warnings && result.warnings.length) {
      const list = document.createElement("ul");
      list.className = "warnings";
      for (const warning of result.warnings) {
        const li = document.createElement("li");
        li.textContent = warning;
        list.append(li);
      }
      root.append(list);
    }

    const assumptionsTitle = document.createElement("h2");
    assumptionsTitle.textContent = "Assumptions";
    root.append(assumptionsTitle);
    const assumptions = document.createElement("ul");
    for (const item of result.assumptions) {
      const li = document.createElement("li");
      li.textContent = item;
      assumptions.append(li);
    }
    root.append(assumptions);

    const tail = document.createElement("p");
    tail.className = "note";
    tail.append(document.createTextNode("Rough estimate, not an exact prediction. "));
    const formulas = document.createElement("a");
    formulas.href = "formulas.html";
    formulas.textContent = "Check the formulas.";
    tail.append(formulas);
    root.append(tail);
  }

  function row(label, value, detail, sub) {
    const tr = document.createElement("tr");
    const name = document.createElement("td");
    name.textContent = label;
    if (sub) name.className = "sub";
    if (detail) {
      const small = document.createElement("span");
      small.className = "detail";
      small.textContent = detail;
      name.append(small);
    }
    const num = document.createElement("td");
    num.className = "num";
    num.textContent = value;
    tr.append(name, num);
    return tr;
  }

  function showError(error) {
    const root = byId("result");
    root.replaceChildren();
    const verdict = document.createElement("p");
    verdict.className = "verdict wont_fit";
    verdict.textContent = "Cannot estimate";
    const message = document.createElement("p");
    message.textContent = error && error.message ? error.message : String(error);
    root.append(verdict, message);
  }

  function estimate(event) {
    if (event) event.preventDefault();
    try {
      render(engine.run(specFromForm(), catalog));
    } catch (error) {
      showError(error);
    }
  }

  fillPrecision(byId("precision"), "");
  fillPrecision(byId("kv-precision"), "");
  fillPrecision(byId("text-precision"), "Same as weights");
  fillPrecision(byId("vae-precision"), "Same as weights");
  fillPrecision(byId("activation-precision"), "");
  byId("precision").value = "bf16";
  byId("kv-precision").value = "fp16";
  byId("activation-precision").value = "fp16";
  ensureComponentRow();

  byId("fit-form").addEventListener("submit", estimate);
  byId("add-component").addEventListener("click", function () {
    byId("components").append(componentRow("", "", "other"));
  });
  for (const input of document.querySelectorAll('input[name="kind"]')) {
    input.addEventListener("change", function () {
      if (currentKind() === "diffusion") {
        byId("precision").value = "fp16";
        byId("activation-precision").value = "fp16";
        byId("text-precision").value = "";
        byId("vae-precision").value = "";
      } else {
        byId("precision").value = "bf16";
        byId("kv-precision").value = "fp16";
      }
      fillPresetList();
      showKind();
      showPresetNote();
    });
  }
  byId("preset").addEventListener("change", function () {
    showKind();
    showPresetNote();
  });

  fetch("presets.json")
    .then(function (response) {
      if (!response.ok) throw new Error("presets");
      return response.json();
    })
    .then(function (data) {
      catalog = data;
      presetsLoaded = true;
    })
    .catch(function () {
      catalog = { version: 1, presets: [] };
      presetsLoaded = false;
    })
    .then(function () {
      fillPresetList();
      showKind();
      showPresetNote();
      estimate();
    });
})();
