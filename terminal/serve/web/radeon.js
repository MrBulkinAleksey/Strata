"use strict";
window.renderRadeons = function (hw, history, requests = []) {
  const panel = document.getElementById("radeon-panel");
  if (!panel) return;
  const cards = hw?.radeons || [];
  panel.hidden = !cards.length;
  const ru = document.documentElement.lang === "ru";
  const value = (x, unit, decimals = 0) => Number.isFinite(x) ? x.toFixed(decimals) + unit : "—";
  const temp = x => value(x, " °C");
  const gib = x => value(x == null ? null : x / 1073741824, "", 1);
  const previous = panel.querySelector("details");
  const expanded = previous?.open ?? false;
  const scroll = previous?.scrollTop ?? 0;
  panel.replaceChildren();
  const mode = hw?.prefill_mode;
  if (mode && cards.length) {
    const reasons = {
      begin: ["ожидание сегмента", "waiting for segment"],
      dual_carry: ["состояние GPU 1 сохранено", "continued on GPU 1"],
      co_read: ["совместное чтение", "co-read"],
      planned: ["заданный план чтения", "planned read"],
      concurrent: ["параллельное чтение", "concurrent read"],
      kv_guard: ["защита KV", "KV guard"],
      shared_kv: ["общий KV", "shared KV"],
      no_mtp: ["MTP выключен", "MTP disabled"],
      dflash: ["DFlash", "DFlash"],
      loop: ["Loop", "Loop"],
      capacity: ["лимит буфера", "buffer limit"],
      kv_layout: ["несовместимый формат KV", "unsupported KV layout"],
      dual_cached: ["продолжение из кеша", "cached continuation"],
      dual_fresh: ["новый контекст", "fresh context"],
      below_threshold: ["ниже порога", "below threshold"],
      windows: ["короткое окно", "short window"],
      reuse: ["повторное использование", "reuse"],
      images: ["изображения", "images"],
      incompatible: ["несовместимый режим", "incompatible mode"]
    };
    const describe = (part) => {
      const label = reasons[part.reason]?.[ru ? 0 : 1] || part.reason;
      const gpu = part.reason.startsWith("dual_") ? "GPU 0 + 1" : "GPU 0";
      return `[${part.start}, ${part.start + part.rows}) · ${part.rows} · ${gpu} (${label})`;
    };
    const summary = (m) => {
      if (!m.segments) return describe(m) + (ru ? " · порог " : " · threshold ") + m.minimum;
      return ru
        ? `новых токенов ${m.total} · порог ${m.minimum} · на двух GPU ${m.dual_rows}`
        : `${m.total} new tokens · threshold ${m.minimum} · ${m.dual_rows} on both GPUs`;
    };
    const note = document.createElement("small");
    note.style.gridColumn = "1 / -1";
    note.textContent = ru ? `Префилл · ${summary(mode)} · генерация на GPU 0`
                          : `Prefill · ${summary(mode)} · decode on GPU 0`;
    const main = document.createElement("div");
    main.textContent = !mode.segments ? "" : mode.rows ? describe(mode) : reasons[mode.reason]?.[ru ? 0 : 1] || mode.reason;
    note.append(main);
    const details = document.createElement("details");
    const title = document.createElement("summary");
    title.textContent = ru ? "Сегменты и последние запросы" : "Segments and recent requests";
    details.append(title);
    // The panel is rebuilt on every metrics tick.
    details.open = expanded;
    const add = (text) => {
      const line = document.createElement("div");
      line.textContent = text;
      details.append(line);
    };
    const show = (m) => {
      for (const part of m.segments || []) add(describe(part));
      if (m.segment_count > m.segments?.length) add(ru ? "Остальные сегменты в журнале" : "See engine log for remaining segments");
    };
    show(mode);
    for (const request of (requests || []).slice(0, 12)) {
      if (!request.prefill_mode) continue;
      add(`#${request.id} · ${summary(request.prefill_mode)}`);
      show(request.prefill_mode);
      for (const extra of request.prefill_continuations || []) {
        add((ru ? "Продолжение · " : "Continuation · ") + summary(extra));
        show(extra);
      }
    }
    note.append(details);
    panel.append(note);
    if (expanded) details.scrollTop = scroll;
  }
  for (const card of cards) {
    const box = document.createElement("article");
    const add = (tag, text, parent = box) => {
      const node = document.createElement(tag);
      node.textContent = text;
      parent.append(node);
      return node;
    };
    const head = add("header", "");
    add("strong", card.name, head);
    add("small", "GPU " + card.index, head);
    const charts = add("div", "");
    for (const [key, label, unit, max] of [
      ["util", ru ? "Загрузка" : "Load", "%", 100],
      ["hotspot", ru ? "Горячая точка" : "Hotspot", " °C", 110]
    ]) {
      const tile = add("div", "", charts);
      add("span", label, tile);
      add("b", value(card[key], unit), tile);
      const points = history?.[`radeon_${card.index}_${key}`] || [];
      let path = "", connected = false;
      points.forEach((v, i) => {
        if (!Number.isFinite(v)) { connected = false; return; }
        path += (connected ? "L" : "M") + i * 100 / Math.max(1, points.length - 1) + "," + (27 - 25 * v / max);
        connected = true;
      });
      const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      svg.setAttribute("viewBox", "0 0 100 30");
      svg.setAttribute("preserveAspectRatio", "none");
      const line = document.createElementNS(svg.namespaceURI, "path");
      line.setAttribute("d", path);
      svg.append(line);
      tile.append(svg);
      if (key === "hotspot" && card.hotspot >= 90) {
        tile.className = "warm";
        add("small", ru ? "Высокая температура" : "High temperature", tile);
      }
    }
    const list = add("dl", "");
    for (const [label, reading] of [
      [ru ? "Чип" : "Edge", temp(card.temp)],
      [ru ? "Память" : "Memory", temp(card.mem_temp)],
      [ru ? "Вентилятор" : "Fan", value(card.fan_rpm, ru ? " об/мин" : " RPM")],
      ["VRAM", gib(card.mem_used) + " / " + gib(card.mem_total) + " GiB"],
      [ru ? "Мощность / лимит" : "Power / limit", value(card.power, "") + " / " + value(card.power_limit, ru ? " Вт" : " W")]
    ]) {
      add("dt", label, list);
      add("dd", reading, list);
    }
    panel.append(box);
  }
};
