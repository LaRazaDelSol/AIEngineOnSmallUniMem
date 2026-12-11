"""Token ids of one user prompt as the GLM server renders it (the model's chat_template.jinja, generation prompt on,
thinking on = the served default), comma-separated for glm_flash_decode --ids. Used by tools/glm/pred_data.sh.

  python3 tok_glm.py "prompt text" [--model ~/ps5lm/glm-exl3] [--no-thinking]
"""
import argparse, json, os

import jinja2
from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("prompt", help="the prompt text, or @FILE to read it from a file")
ap.add_argument("--model", default=os.path.expanduser("~/ps5lm/glm-exl3"))
ap.add_argument("--no-thinking", action="store_true")
a = ap.parse_args()
if a.prompt.startswith("@"):
    a.prompt = open(a.prompt[1:], encoding="utf-8").read()
env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False)
with open(os.path.join(a.model, "chat_template.jinja"), encoding="utf-8") as fh:
    tmpl = env.from_string(fh.read())
text = tmpl.render(messages=[{"role": "user", "content": a.prompt}], add_generation_prompt=True, enable_thinking=not a.no_thinking)
if a.no_thinking and text.endswith("<think>"):
    text += "</think>"   # the template has no off switch: the empty think block the server uses (O1)
tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
print(",".join(str(i) for i in tok.encode(text, add_special_tokens=False).ids))
