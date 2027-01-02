// Timed starts and stops (ft mgr): the list under the launch profiles and its editor dialog.
// The manager does the work at the given time, so this page does not have to stay open.
"use strict";

window.FTSchedule = (() => {
  const { esc, $, t, homePath } = FT;
  const ALL = [0, 1, 2, 3, 4, 5, 6], WEEKDAYS = [0, 1, 2, 3, 4];  // Monday is 0, as the manager counts
  let items = [], names = [];

  const locale = () => (FTI18N.lang === "ja" ? "ja-JP" : "en-US");
  // the manager sends its own wall clock without a zone: show those digits whatever this browser's zone is
  const dateOf = (s) => new Date(s).toLocaleDateString(locale(), { month: "numeric", day: "numeric", weekday: "short" });
  const whenOf = (s) => `${dateOf(s)} ${s.slice(11, 16)}`;
  const dayName = (d) => new Date(2024, 0, 1 + d).toLocaleDateString(locale(), { weekday: "short" });  // 2024-01-01 was a Monday
  const sameDays = (a, b) => a.length === b.length && a.every((d, i) => d === b[i]);

  function repeatText(e) {
    if (!e.days.length) return t("sch_once_on", { date: dateOf(`${e.date}T${e.time}`) });
    if (sameDays(e.days, ALL)) return t("sch_daily");
    if (sameDays(e.days, WEEKDAYS)) return t("sch_weekdays");
    return e.days.map(dayName).join(t("sch_day_sep"));
  }

  function lastText(e) {
    if (!e.last) return "";
    const bad = !["started", "stopped", "already", "not_running"].includes(e.last.result);
    const text = t("sch_last", { when: whenOf(e.last.due), result: t("sch_r_" + e.last.result) })
      + (e.last.detail ? ` (${homePath(e.last.detail)})` : "");
    return `<div class="small ${bad ? "warn-text" : "muted"}">${esc(text)}</div>`;
  }

  const ICONS = {
    edit: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4z"/></svg>',
    del: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 6h18"/><path d="M8 6V4h8v2"/><path d="M19 6l-1 14H6L5 6"/><path d="M10 11v6M14 11v6"/></svg>',
  };
  const iconBtn = (act, i, label) =>
    `<button class="icon-btn ${act === "del" ? "danger" : ""}" data-act="${act}" data-i="${i}" title="${esc(label)}" aria-label="${esc(label)}">${ICONS[act]}</button>`;

  async function load() {
    let doc;
    try {
      doc = await FT.raw("/schedules");
      names = ((await FT.raw("/profiles")).profiles || []).map((p) => p.name);
    } catch (e) { if (e.status === 404) $("#schedule").hidden = true; return; }
    items = doc.schedules;
    $("#schedule").hidden = false;
    $("#btn-schedule-add").hidden = !FT.canWrite;
    // only worth a line when the two clocks disagree (another zone, a WSL clock that fell behind)
    const off = Math.abs(new Date(doc.now) - Date.now()) > 3 * 60000;
    $("#schedule-clock").hidden = !off;
    $("#schedule-clock").textContent = off ? t("sch_clock", { now: whenOf(doc.now) }) : "";
    $("#schedules").innerHTML = items.map((e, i) => {
      const gone = e.action === "start" && !names.includes(e.profile);
      return `<div class="profile">
        <input type="checkbox" data-i="${i}" ${e.enabled ? "checked" : ""} ${FT.canWrite ? "" : "disabled"}
               title="${esc(t("sch_enabled"))}" aria-label="${esc(t("sch_enabled"))}" style="margin-top:5px">
        <div style="flex:1;min-width:0">
          <div ${e.enabled ? "" : 'class="muted"'}><b>${esc(e.time)}</b> ${esc(e.action === "start" ? t("sch_row_start", { name: e.profile }) : t("sch_row_stop"))}</div>
          <div class="small muted">${esc(repeatText(e))}${e.next && e.days.length ? " · " + esc(t("sch_next", { when: whenOf(e.next) })) : ""}</div>
          ${gone ? `<div class="small warn-text">${esc(t("sch_profile_gone"))}</div>` : ""}
          ${lastText(e)}
        </div>
        <div style="display:flex;gap:4px;flex-shrink:0;align-self:center" ${FT.canWrite ? "" : "hidden"}>
          ${iconBtn("edit", i, t("dash_edit"))}${iconBtn("del", i, t("dash_delete"))}
        </div></div>`;
    }).join("") || `<div class="small muted">${esc(t("sch_none"))}</div>`;
  }

  const body = (e, over) => ({ action: e.action, profile: e.profile, time: e.time, days: e.days, date: e.date, enabled: e.enabled, ...over });
  const save = (e, json) => FT.raw(e?.id ? `/schedules/${e.id}` : "/schedules", { method: e?.id ? "PUT" : "POST", json });
  const errorText = (e) => e.body?.detail || e.body?.error || e.message;

  async function toggle(e, on) {
    // a one-time entry that has run is switched on again for the next time the clock shows its time
    const past = !e.days.length && `${e.date}T${e.time}` <= (await FT.raw("/schedules")).now;
    await save(e, body(e, { enabled: on, ...(on && past ? { date: null } : {}) }));
  }

  function edit(e) {
    const cur = e || { action: "start", profile: names[0], time: "", days: ALL, date: null, enabled: true };
    const d = document.createElement("dialog");
    d.className = "ask";
    const radio = (name, value, on, label) =>
      `<label><input type="radio" name="${name}" value="${value}" ${on ? "checked" : ""}> ${esc(label)}</label>`;
    d.innerHTML = `<form method="dialog" class="stack">
      <b>${esc(t(e ? "sch_edit_title" : "sch_add_title"))}</b>
      <div style="display:flex;gap:16px;align-items:center;flex-wrap:wrap">
        <input type="time" id="sch-time" value="${esc(cur.time)}" required aria-label="${esc(t("sch_time"))}">
        ${radio("sch-act", "start", cur.action === "start", t("sch_act_start"))}
        ${radio("sch-act", "stop", cur.action === "stop", t("sch_act_stop"))}
      </div>
      <label id="sch-profile-row" class="small">${esc(t("sch_profile"))}
        <select id="sch-profile" style="display:block;width:100%;margin-top:2px">${[...new Set([...(cur.profile ? [cur.profile] : []), ...names])]
          .map((n) => `<option ${n === cur.profile ? "selected" : ""}>${esc(n)}</option>`).join("")}</select></label>
      <div style="display:flex;gap:16px">
        ${radio("sch-rep", "weekly", cur.days.length, t("sch_rep_weekly"))}
        ${radio("sch-rep", "once", !cur.days.length, t("sch_rep_once"))}
      </div>
      <div id="sch-days" style="display:flex;gap:4px 12px;flex-wrap:wrap">${ALL.map((n) =>
        `<label><input type="checkbox" value="${n}" ${(cur.days.length ? cur.days : ALL).includes(n) ? "checked" : ""}> ${esc(dayName(n))}</label>`).join("")}</div>
      <label id="sch-date-row" class="small">${esc(t("sch_date"))}
        <input type="date" id="sch-date" value="${esc(e && e.enabled && cur.date ? cur.date : "")}" style="display:block;margin-top:2px"></label>
      <div id="sch-err" class="small" style="color:var(--bad)"></div>
      <div style="display:flex;gap:8px;justify-content:flex-end">
        <button type="button" id="sch-cancel">${esc(t("cancel"))}</button>
        <button type="button" id="sch-save" class="primary">${esc(t("save"))}</button></div>
    </form>`;
    document.body.append(d);
    const picked = (name) => $(`input[name=${name}]:checked`, d).value;
    const sync = () => {
      $("#sch-profile-row", d).hidden = picked("sch-act") !== "start";
      $("#sch-days", d).hidden = picked("sch-rep") !== "weekly";
      $("#sch-date-row", d).hidden = picked("sch-rep") !== "once";
    };
    d.addEventListener("change", sync);
    sync();
    const submit = async () => {
      const err = (key) => { $("#sch-err", d).textContent = t(key); };
      const action = picked("sch-act"), weekly = picked("sch-rep") === "weekly";
      const time = $("#sch-time", d).value.slice(0, 5), profile = $("#sch-profile", d).value;
      const days = weekly ? [...d.querySelectorAll("#sch-days input:checked")].map((c) => +c.value) : [];
      if (!time) return err("sch_err_time");
      if (action === "start" && !profile) return err("sch_err_profile");
      if (weekly && !days.length) return err("sch_err_days");
      try {
        await save(e, { action, time, profile: action === "start" ? profile : null, days, date: weekly ? null : $("#sch-date", d).value || null, enabled: true });
        d.close(); load();
      } catch (x) {
        const text = errorText(x);
        $("#sch-err", d).textContent = text === "that time has already passed" ? t("sch_err_past") : String(text);
      }
    };
    $("#sch-save", d).onclick = submit;
    $("#sch-cancel", d).onclick = () => d.close();
    $("form", d).addEventListener("submit", (ev) => { ev.preventDefault(); submit(); });
    d.addEventListener("close", () => d.remove());
    d.showModal();
    $("#sch-time", d).focus();
  }

  function init() {
    $("#btn-schedule-add").onclick = () => edit(null);
    $("#schedules").onchange = (ev) => {
      const box = ev.target.closest("input[type=checkbox]"); if (!box) return;
      toggle(items[+box.dataset.i], box.checked).catch((x) => FT.notice(errorText(x), t("sch_title"))).finally(load);
    };
    $("#schedules").onclick = async (ev) => {
      const b = ev.target.closest("button[data-act]"); if (!b) return;
      const e = items[+b.dataset.i];
      if (b.dataset.act === "edit") return edit(e);
      const what = `${e.time} ${e.action === "start" ? t("sch_row_start", { name: e.profile }) : t("sch_row_stop")}`;
      if (!await FT.ask(t("sch_confirm_delete", { what }), { title: t("dash_delete"), ok: t("dash_delete"), danger: true })) return;
      FT.raw(`/schedules/${e.id}`, { method: "DELETE" }).catch((x) => FT.notice(errorText(x), t("dash_delete"))).finally(load);
    };
    load();
    setInterval(load, 15000);
  }

  return { init, load };
})();
