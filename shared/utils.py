import json

def to_json(input: str, indent: int = 4):
    return json.dumps(input, indent=indent)

input = """
### System 
** You are a data extraction bot so return valid json ** 

Explain the big bang in ur own terms in like 3 lines

### Example Ouput

{
  response: "`your answer goes here`",
  provider: "ur name which is __ainame__ foes here"
}
"""