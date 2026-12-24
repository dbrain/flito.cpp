# Letting an LLM call flito

The drawing model does what the words say and nothing more: "a santa made of bread" gives an ordinary Santa, while "golden-brown crusty body, braided
dough beard, raisin eyes" gives one made of bread. An LLM is good at writing that second line, and at saying what kind of thing it is.

## Ready to run

    python3 examples/describe.py "a santa made of bread" --llm http://localhost:11434/v1 --model YOUR_MODEL --out santa.glb

Works with any server that speaks OpenAI's chat API (llama.cpp, Ollama, vLLM, LM Studio, or a hosted one with its key in `LLM_API_KEY`).
The instructions are in `examples/system_prompt.txt`: change them to taste. `examples/describe.py` shows how the answer becomes a request.

## As a tool for an agent

Give the agent this tool, and add the "prompt" and "pose" rules from `examples/system_prompt.txt` to its instructions:

    {
      "type": "function",
      "function": {
        "name": "make_3d_model",
        "description": "Makes a textured 3D model (.glb) of one thing from a detailed visual description. Takes about 10 seconds.",
        "parameters": {
          "type": "object",
          "properties": {
            "prompt": { "type": "string", "description": "What it looks like: the thing first, then the colours, materials and textures of all its parts, 25 to 60 words. One subject, no scene, pose or background." },
            "pose": { "type": "string", "enum": ["person", "animal", "limbless", "vehicle", "building", "object"] },
            "animations": { "type": "object", "additionalProperties": { "type": "string" }, "description": "Only for person and animal. Name to movement, such as {\"Walk\": \"a person walks forward\"}. Describe what the limbs do." },
            "seed": { "type": "integer", "description": "Another number gives another version." }
          },
          "required": ["prompt", "pose"]
        }
      }
    }

Post its arguments unchanged to `/v1/generate`; the answer is the .glb. With `?wait=0` the answer is a job instead: ask `/v1/jobs/ID` until its
`status` is `completed`, then get `/v1/jobs/ID/result`. `/v1/jobs/ID/picture` is the picture it was made from, which a model that sees images can check.

## Good to know

- To try again with the same description, change `seed`. That is also quicker, as the description is not read again.
- More motions for a finished model: post it to `/v1/animate` as `model`, with `request={"animations": {...}}`. About half a second each.
- People and human-like creatures come with Mixamo's bone names in a T-pose, so other tools' clips fit too.
- flito needs under 0.8 GiB of VRAM, so it often fits beside a local LLM.
- All request fields are described at the top of `src/server.cpp`.
