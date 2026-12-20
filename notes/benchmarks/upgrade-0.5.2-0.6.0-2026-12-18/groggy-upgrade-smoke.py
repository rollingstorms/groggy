import sys, shutil, json
from pathlib import Path
from hashlib import sha256
from importlib.metadata import version
import groggy as gr

root = Path("fixture")
mode = sys.argv[1]
print("VERSION", version("groggy"), flush=True)

def values(m):
    return list(m.to_list()) if hasattr(m, "to_list") else list(m)

def visible(g):
    n = {i:g.get_node_attr(i,"name") for i in range(len(g.nodes))}
    return {
        "nodes": sorted((n[i], g.get_node_attr(i,"count"), g.get_node_attr(i,"enabled")) for i in n),
        "edges": sorted((n[g.edge_endpoints(i)[0]], n[g.edge_endpoints(i)[1]], g.get_edge_attr(i,"label"), g.get_edge_attr(i,"weight")) for i in range(len(g.edges))),
    }

expected = {"nodes": [("Draft",2,True),("Review",3,False),("Ship",5,True)],
            "edges": [("Draft","Review","depends",1.25),("Review","Ship","approves",2.5)]}

def make():
    g=gr.Graph(directed=True)
    a=g.add_node(name="Draft", count=2, enabled=True)
    b=g.add_node(name="Review", count=3, enabled=False)
    c=g.add_node(name="Ship", count=5, enabled=True)
    g.add_edge(a,b,weight=1.25,label="depends")
    g.add_edge(b,c,weight=2.5,label="approves")
    got=visible(g)
    assert got == expected, (got,expected)
    assert [type(v[2]) for v in got["nodes"]] == [bool]*3
    return g

def verify(g):
    got=visible(g)
    assert got == expected, (got,expected)
    assert [type(v[1]) for v in got["nodes"]] == [int]*3
    assert [type(v[2]) for v in got["nodes"]] == [bool]*3
    assert [type(v[3]) for v in got["edges"]] == [float]*2
    print(json.dumps(got), flush=True)

if mode=="make-old":
    root.mkdir(exist_ok=True)
    g=make()
    print("Graph.save_bundle exists:", hasattr(g,"save_bundle"))
    if hasattr(g,"save_bundle"):
        g.save_bundle(str(root/"old.bundle"))
    else:
        gr.GraphTable(nodes=g.nodes.table(), edges=g.edges.table()).save_bundle(str(root/"old.bundle"))
elif mode in ("read-old", "read-new"):
    bundle=root/"old.bundle"
    if mode=="read-new":
        bundle=root/"old-for-06-checked.bundle"
        shutil.copytree(root/"old.bundle",bundle)
    before={p.name:sha256(p.read_bytes()).hexdigest() for p in bundle.iterdir()}
    table=gr.GraphTable.load_bundle(str(bundle))
    g=table.to_graph()
    verify(g)
    print("Restored directed:",g.is_directed() if callable(g.is_directed) else g.is_directed, flush=True)
    assert before=={p.name:sha256(p.read_bytes()).hexdigest() for p in bundle.iterdir()}
    if mode=="read-new":
        g.save_archive(root/"converted.gga")
        verify(gr.Graph.load_archive(root/"converted.gga"))
elif mode=="same-api":
    g=make()
    names=sorted(values(g.nodes[g.nodes["enabled"] == True].nodes["name"]))
    assert names == ["Draft","Ship"], names
    print("Filter names:",names)
elif mode=="publish":
    g=gr.Graph()
    print("initial",(g.current_state_id() if callable(g.current_state_id) else g.current_state_id) if hasattr(g,"current_state_id") else None)
    n=g.add_node(value=1)
    print("after add",(g.current_state_id() if callable(g.current_state_id) else g.current_state_id) if hasattr(g,"current_state_id") else None)
    sel=g.nodes[[n]]
    print("before", values(sel.nodes["value"]))
    g.set_node_attr(n,"value",2)
    print("held",values(sel.nodes["value"]),"fresh",values(g.nodes[[n]].nodes["value"]))
