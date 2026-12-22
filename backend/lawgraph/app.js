const el = id => document.getElementById(id)
const examples = [el("question").value,"Кому поручено утвердить положение по НД-102041274?"]
let active
function clearResults() {
  active?.abort()
  el("results").hidden = true
  for (const id of ["sources","answer","path","mode","status"]) el(id).replaceChildren()
  el("submit").disabled = false
}
for (const id of ["key","question"]) el(id).oninput = clearResults
document.querySelectorAll(".examples button").forEach((button,i) => {
  button.onclick = () => {clearResults(); el("question").value = examples[i]}
})
function append(parent,tag,text) {
  const child = document.createElement(tag)
  child.textContent = text
  parent.append(child)
  return child
}
function show(data) {
  el("answer").textContent = data.answer
  el("mode").textContent = {"abstain":"Нет подтверждения","extractive":"Извлечение цитаты","llm-select":"Цитату выбрала Qwen3 8B","fallback":"Резервный выбор цитаты"}[data.mode]
  el("path").textContent = data.path.length ? "1 → "+data.path[1]+" → 2" : data.sources.length ? "Прямое совпадение" : "Нет источников для ответа"
  data.sources.forEach((s,i) => {
    const node = append(el("sources"),"details","")
    append(node,"summary",(i+1)+". "+s.title)
    append(node,"small",s.method)
    const p = append(node,"p","")
    const pos = s.body.indexOf(data.answer)
    if(pos<0) p.textContent = s.body
    else {
      node.open = true
      p.append(s.body.slice(0,pos))
      append(p,"mark",data.answer)
      p.append(s.body.slice(pos+data.answer.length))
    }
  })
}
el("query").onsubmit = async event => {
  event.preventDefault()
  clearResults()
  active = new AbortController()
  const signal = active.signal
  el("submit").disabled = true
  el("status").textContent = "Ищем в доступных документах…"
  try {
    const response = await fetch("/stream",{method:"POST",signal,headers:{
      "Content-Type":"application/json","Authorization":"Bearer "+el("key").value.trim()
    },body:JSON.stringify({question:el("question").value})})
    if(!response.ok) throw Error([401,403].includes(response.status)?"Проверьте ключ читателя":"Запрос не выполнен")
    let buffer = "", done = false
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
    while(true) {
      const chunk = await reader.read()
      if(chunk.done) break
      buffer += chunk.value
      const frames = buffer.split("\n\n")
      buffer = frames.pop()
      for(const frame of frames) {
        const [type,line] = frame.split("\n")
        const data = JSON.parse(line.slice(6))
        if(type==="event: error") throw Error(data)
        if(type==="event: stage") el("status").textContent = data==="search"?"Проверяем связи…":"Выбираем цитату…"
        if(type==="event: delta") {el("results").hidden=false; el("answer").append(data)}
        if(type==="event: result") {show(data); done=true}
      }
    }
    if(!done) throw Error("Поток прерван")
    el("status").textContent = "Поиск завершён"
  } catch(e) {
    if(!signal.aborted) {el("results").hidden=true; el("status").textContent=e.message}
  } finally {if(!signal.aborted) el("submit").disabled=false}
}

fetch("/health").then(response => response.json()).then(data => {
  el("provider").textContent = data.llm && data.embedding
      ? "Локальный vLLM · Qwen3 8B и E5"
      : "Локальный поиск по словам и графу"
}).catch(() => {el("provider").textContent="Ошибка проверки сервисов"})
