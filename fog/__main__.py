from .devices import discover, select

if __name__ == "__main__":
    found = discover()
    allowed = {d.id for d in select(found=found)}
    for d in found:
        note = "allowed" if d.id in allowed else f"same GPU as {d.same_as}" if d.same_as else "opt-in" if d.kind == "cpu" else "not in FOG_DEVICES"
        print(f"{d.id:10} {d.name:42} {d.memory / 2**30:5.1f} GB   {note}")
