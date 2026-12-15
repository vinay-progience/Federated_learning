"""Reads NVFlare's long log on stdin and prints only what matters, in plain words: the hospitals' own [PRIVATE] lines (who they are,
how much noise, how much privacy used) plus the server's steps. Every round is shown, because with noise the numbers never fully
stop moving, and the server's early-stop check after each round. The full log is kept by tools/run_private.sh in /tmp/age_split_<run>.log."""

import re
import sys

FLOAT = r"-?\d+\.\d+(?:e[+-]?\d+)?"
total, round_no, saved = "?", 0, "weights.npy"
block, collecting, nums = [], False, []
shown_plan = False
passthrough = False
noisy = True  # set from the hospitals' PLAN line


def say(text):
    print(text, flush=True)


def finish_round():
    global block
    biggest = max(abs(v) for v in nums)
    for b in block:
        say(b)
    say(f"   3. server applied the {len(nums)} corrections to its numbers (biggest single change: {biggest:.4f})")
    block = []


for raw in sys.stdin:
    line = raw.rstrip("\n")
    if passthrough or line.startswith("RESULTS  ("):  # the end-of-run report (results_report.py) is already plain language: show it as is
        if not passthrough:
            say("\n" + "=" * 118)
            passthrough = True
        say(line)
        continue
    if collecting:  # the server's step is printed as a block of numbers; read it to its end
        nums += [float(v) for v in re.findall(FLOAT, line)]
        if "]]" in line:
            collecting = False
            finish_round()
        continue
    if "[PRIVATE]" in line:
        text = line[line.index("[PRIVATE]") + len("[PRIVATE] "):]
        if text.startswith("START"):
            say("  " + text[len("START "):])
        elif text.startswith("PLAN"):
            noisy = "NO NOISE" not in text
            if "site-1" in text and not shown_plan:  # all three hospitals plan the same; show it once
                shown_plan = True
                say("  privacy plan: " + text.split(": ", 1)[1])
        elif text.startswith("FINISHED"):
            say("  " + text[len("FINISHED "):])
        else:
            block.append("      " + text)
    elif "AVERAGING" in line:
        say("\n  " + line[line.index("AVERAGING"):])
    elif "EARLY-STOP" in line:
        text = line[line.index("EARLY-STOP"):]
        say("   4. " + text.replace("EARLY-STOP: ", "").replace("EARLY-STOP ", "stop check, "))
    elif "with early stopping (at most" in line:
        total = re.search(r"at most (\d+) rounds", line).group(1)
    elif "Loaded initial model" in line:
        say("start: the server begins with every number set to 0 (it knows nothing yet)")
    elif re.search(r"Round \d+ started", line):
        round_no = int(re.search(r"Round (\d+) started", line).group(1)) + 1
        block = [f"\nROUND {round_no} (at most {total})", "   1. server sends its current numbers to site-1 (young), site-2 (middle), site-3 (old); each hospital replies:"] + block
    elif "aggregating" in line:
        block.append("   2. server averaged the three noisy replies (it never saw a patient or an exact report)" if noisy else
                     "   2. server averaged the three replies (exact summaries: no noise in this baseline run; it never saw a patient)")
    elif "Newton-Raphson updates:" in line:
        nums = [float(v) for v in re.findall(FLOAT, line)]
        collecting = "]]" not in line
        if not collecting:
            finish_round()
    elif "Saved numpy model" in line:
        saved = line.split("to: ")[-1]
    elif "result location" in line:
        say(f"\nDONE after {round_no} rounds (limit {total}). Final numbers saved in {saved}")
    elif "Traceback" in line or ("Error" in line and "Unable to load model" not in line):
        say("!! " + line)
