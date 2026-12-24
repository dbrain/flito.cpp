#!/usr/bin/env python3
"""One line of text -> an LLM writes the full description -> flito makes the model. Needs only Python.

  describe.py "a santa made of bread" --llm http://localhost:8080/v1 [--model NAME] [--flito http://localhost:8098] [--out santa.glb]

--llm: any server that speaks OpenAI's chat API: llama.cpp, Ollama (http://localhost:11434/v1), vLLM, LM Studio, or a hosted one,
with its key in LLM_API_KEY.
"""
import argparse, json, os, sys, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


def post(url, body, headers={}):
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(request, timeout=600) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{url}: {e.code} {e.read().decode(errors='replace')[:500]}")
    except urllib.error.URLError as e:
        raise SystemExit(f"{url}: {e.reason}")


def describe(idea, llm, model):
    with open(os.path.join(HERE, "system_prompt.txt")) as f:
        system = f.read()
    key = os.environ.get("LLM_API_KEY")
    body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": idea}], **({"model": model} if model else {})}
    answer = json.loads(post(llm.rstrip("/") + "/chat/completions", body, {"Authorization": "Bearer " + key} if key else {}))
    text = answer["choices"][0]["message"]["content"].split("</think>")[-1]
    try:
        return json.loads(text[text.index("{"):text.rindex("}") + 1])
    except ValueError:
        raise SystemExit("the LLM did not answer with JSON:\n" + text)


def request_for(sheet, seed):
    pose, r = sheet.get("pose", "any"), {"prompt": sheet["prompt"], "seed": seed}
    if pose == "held": # its prompt describes the view itself
        return {**r, "pose": "none", "held": True, "facing": "right"}
    r["pose"] = pose
    if pose in ("person", "animal", "limbless"):
        r |= {"rig": True, "parts": sheet.get("parts", []), "animations": sheet.get("animations", {})}
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("idea")
    p.add_argument("--llm", required=True)
    p.add_argument("--model", help="if the LLM server has several")
    p.add_argument("--flito", default="http://localhost:8098")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="model.glb")
    a = p.parse_args()
    request = request_for(describe(a.idea, a.llm, a.model), a.seed)
    print(json.dumps(request, indent=2, ensure_ascii=False), file=sys.stderr)
    glb = post(a.flito.rstrip("/") + "/v1/generate", request)
    with open(a.out, "wb") as f:
        f.write(glb)
    print(a.out)


if __name__ == "__main__":
    main()
