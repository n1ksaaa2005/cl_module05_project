from collections import deque

def build_graph(sent):
    g={}; info={}
    for t in sent["tokens"]:
        i=int(t[0]); head=int(t[6])
        info[i]={"id":i,"form":t[1],"lemma":t[2],"upos":t[3],"head":head,"deprel":t[7]}
        g.setdefault(i,set())
        if head:
            g.setdefault(head,set()); g[i].add(head); g[head].add(i)
    return g,info

def shortest_path(g,a,b,max_edges=6):
    q=deque([(a,[a])]); seen={a}
    while q:
        node,path=q.popleft()
        if node==b: return path
        if len(path)-1>=max_edges: continue
        for nb in sorted(g.get(node,())):
            if nb not in seen:
                seen.add(nb); q.append((nb,path+[nb]))
    return None

def path_signature(info,path):
    if not path: return ""
    if len(path)==1: return str(path[0])
    parts=[]
    for a,b in zip(path,path[1:]):
        if info[b]["head"]==a:
            parts.append(f"{a} -{info[b]['deprel']}-> {b}")
        elif info[a]["head"]==b:
            parts.append(f"{a} <-{info[a]['deprel']}- {b}")
        else:
            parts.append(f"{a} -?-> {b}")
    return " | ".join(parts)

def relation_class(info,path,config):
    if not path: return "OUT_OF_SCOPE"
    edges=len(path)-1
    if edges==1: return "DIRECT"
    if edges==2:
        labels = [info[y]["deprel"] if info[y]["head"]==x
                  else info[x]["deprel"]
                  for x,y in zip(path,path[1:])]
        if any(label in config.get("effective_via",[]) for label in labels):
            return "EFFECTIVE_DIRECT"
    if edges<=int(config.get("max_edges",3)): return "MEDIATED"
    return "OUT_OF_SCOPE"

def extract(sentences,config):
    rows=[]
    allowed=set(config["direct_deprels"])|set(config.get("effective_via",[]))
    for sent in sentences:
        g,info=build_graph(sent)
        predicates=[x for x in info.values() if x["upos"] in config["predicate_upos"]]
        fillers=[x for x in info.values() if x["upos"] in config["filler_upos"]]
        for pred in predicates:
            for fill in fillers:
                if pred["id"]==fill["id"]: continue
                path=shortest_path(g,pred["id"],fill["id"],config["max_edges"])
                cls=relation_class(info,path,config)
                if cls=="OUT_OF_SCOPE": continue
                if cls=="DIRECT":
                    if fill["head"]!=pred["id"]: continue
                    if fill["deprel"] not in config["direct_deprels"]: continue
                edge_labels = [info[y]["deprel"] if info[y]["head"]==x
                               else info[x]["deprel"]
                               for x,y in zip(path,path[1:])]
                if cls!="DIRECT" and not any(x in allowed for x in edge_labels): continue
                rows.append({"sentence_id":sent["sent_id"],"predicate_id":pred["id"],"predicate":pred["form"],
                "predicate_lemma":pred["lemma"],"filler_id":fill["id"],"filler":fill["form"],"filler_lemma":fill["lemma"],
                "path":"->".join(map(str,path)),"path_signature":path_signature(info,path),
                "path_edges":len(path)-1,"role":fill["deprel"],"relation_class":cls})
    return rows
