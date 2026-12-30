"""table of the best known scores of the test set"""
import sys,json,glob,os; sys.path.insert(0,"../bench"); import check as K
B="../testset/"; o=["instance,targets,capacity,score_s,flight_time_s,flights"]
for f in sorted(glob.glob(B+"solutions/*.json")): s=json.load(open(f)); I=json.load(open(B+"instances/%s.json"%s["instance"])); c=K.check(I,s); assert not c["errors"],f; o.append("%s,%d,%d,%.1f,%.1f,%d"%(s["instance"],len(I["targets"]),I["capacity"],c["score"],c["flight_time"],c["flights"]) if "flight_time" in c else "%s,%d,%d,%.1f,%.1f,%d"%(s["instance"],len(I["targets"]),I["capacity"],c["score"],sum(l["time"] for x in s["flights"] for l in x["legs"])+I["run_in"]*len(I["targets"]),len(s["flights"])))
open(B+"RESULTS.csv","w").write("\n".join(o)+"\n"); print(len(o)-1,"plans")
