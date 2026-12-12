const byteValues=new Map();
let extra=256;
for(let byte=0;byte<256;byte++){
 const visible=byte>=33&&byte<=126||byte>=161&&byte<=172||byte>=174;
 byteValues.set(String.fromCodePoint(visible?byte:extra++),byte);
}
const decoder=new TextDecoder('utf-8',{fatal:true});
export function tokenText(vocabulary){
 const bytes=Uint8Array.from(vocabulary,char=>byteValues.get(char));
 try{return JSON.stringify(decoder.decode(bytes))}
 catch{return `[bytes ${[...bytes].map(byte=>byte.toString(16).padStart(2,'0')).join(' ')}]`}
}
