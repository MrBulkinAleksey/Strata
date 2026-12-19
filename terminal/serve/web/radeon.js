"use strict";
window.renderRadeons = function (hw, history) {
  const panel = document.getElementById("radeon-panel");
  if (!panel) return;
  const cards = hw?.radeons || [];
  panel.hidden = !cards.length;
  const ru = document.documentElement.lang === "ru";
  const value = (x, unit, decimals = 0) => Number.isFinite(x) ? x.toFixed(decimals) + unit : "—";
  const temp = x => value(x, " °C");
  const gib = x => value(x == null ? null : x / 1073741824, "", 1);
  panel.replaceChildren();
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
