"""Run: uvicorn server:app  then open http://localhost:8000 (local demo, no auth)."""
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

import agent

app = FastAPI()

class Msg(BaseModel):
    email: str
    text: str

@app.post("/chat")
def chat(m: Msg):
    return StreamingResponse(agent.chat(m.email.lower(), m.text), media_type="text/plain")

@app.get("/tickets")
def tickets():
    return list(agent.load().values())

@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE

PAGE = """<!doctype html><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ShopKart Support</title>
<style>body{font:15px system-ui;max-width:700px;margin:auto;padding:16px}
input,button{font:inherit;padding:8px}#log div,pre{white-space:pre-wrap;margin:8px 0}</style>
<h2>ShopKart Support</h2>
<input id="email" value="demo@example.com">
<div id="log"></div>
<input id="box" placeholder="Type your message" size="40">
<button id="send">Send</button> <button id="mic">🎤 Speak</button>
<h3>Tickets and escalations</h3><pre id="dash"></pre>
<script>
const $ = id => document.getElementById(id);
function line(t){const d=document.createElement('div');d.textContent=t;$('log').append(d);return d}
let busy=false;
async function send(text, voice){
  if(!text||busy)return; busy=true; $('box').value=''; line('You: '+text);
  const out=line('Agent: '), dec=new TextDecoder(); let reply='';
  const r=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({email:$('email').value,text})});
  const rd=r.body.getReader();
  for(;;){const {done,value}=await rd.read(); if(done)break;
    reply+=dec.decode(value,{stream:true}); out.textContent='Agent: '+reply}
  if(voice)speechSynthesis.speak(new SpeechSynthesisUtterance(reply));
  busy=false; refresh();
}
async function refresh(){
  const t=await (await fetch('/tickets')).json();
  $('dash').textContent=t.map(x=>`${x.id} [${x.status}/${x.priority}] ${x.title}`+
    (x.handoff?'\\n  - '+x.handoff.summary.join('\\n  - '):'')).join('\\n')||'None yet';
}
$('send').onclick=()=>send($('box').value);
$('box').onkeydown=e=>{if(e.key==='Enter')send($('box').value)};
$('mic').onclick=()=>{const S=window.SpeechRecognition||window.webkitSpeechRecognition;
  if(!S)return alert('Voice input is not supported in this browser');
  const s=new S();s.lang='en-IN';s.onresult=e=>send(e.results[0][0].transcript,true);s.start()};
setInterval(refresh,3000); refresh();
</script>"""
