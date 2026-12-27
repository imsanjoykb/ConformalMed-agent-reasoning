"""All prompts used by the logical agents (frozen before calibration; hashed into every checkpoint)."""
ROLES = {
 "single": "Choose the single best option.",
 "diagnostic": "You are the diagnostic agent. Identify the condition or finding that best explains the information, then choose the option it supports.",
 "evidence": "You are the evidence agent. Check each option against the stated facts and established medical evidence, reject unsupported options, and choose the best supported one.",
 "reasoning": "You are the clinical reasoning agent. Compare alternative explanations, eliminate options that conflict with the findings, and choose the most likely one.",
}
PANEL = ["diagnostic", "evidence", "reasoning"]
REPLY = " Reply with one letter only."

def prefix(item):
    ctx = f"Abstract: {item['context']}\n" if item.get("context") else ""
    opts = "\n".join(f"{k}. {v}" for k, v in item["options"].items())
    return f"Medical question.\n{ctx}Question: {item['question']}\nOptions:\n{opts}\n\n"

def role_suffix(role):
    return ROLES[role] + REPLY

def _opinion(name, p, letters):
    top = sorted(range(len(p)), key=lambda i: -p[i])[:2]
    return f"{name}: " + ", ".join(f"{letters[i]} {100 * p[i]:.0f}%" for i in top)

def critic_suffix(panel_probs, letters):
    """panel_probs: {role: list of probabilities averaged over the available backbones}."""
    ops = "; ".join(_opinion(r.capitalize() + " agent", panel_probs[r], letters) for r in PANEL)
    return f"Panel opinions. {ops}. You are the critic agent. Find where the panel disagrees or reasons wrongly, correct it, and choose the best option." + REPLY

def debate_suffix(role, answers):
    """One debate round: the agent sees the other agents' letters and may revise its own."""
    others = "; ".join(f"{r} agent: {answers[r]}" for r in PANEL if r != role)
    return f"{ROLES[role]} Your first answer was {answers[role]}. Other agents answered {others}. Reconsider and give your final answer." + REPLY
