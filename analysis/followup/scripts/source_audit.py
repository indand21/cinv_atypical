"""Explicit primary-source extraction ledger and comparison to frozen inputs."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'inputs/legacy_model'))
from model_parameters import PK,KI,RECEPTORS

SOURCES={
 'S1':('Bymaster et al. 1997','In vitro and in vivo biochemistry of olanzapine','https://www.psychiatrist.com/wp-content/uploads/2021/02/18650_vitro-vivo-biochemistry-olanzapine-novel-atypical.pdf','Author report of assay data; Tables 1-4 refer to underlying primary studies; mixed species and assay bases'),
 'S2':('Shahid et al. 2009','Asenapine: a novel psychopharmacologic agent with a unique human receptor signature','https://pubmed.ncbi.nlm.nih.gov/18308814/','Primary cloned human receptor study; abstract reports rounded pKi values and muscarinic limit'),
 'S3':('Schoemaker et al. 1997','Neurochemical characteristics of amisulpride','https://pubmed.ncbi.nlm.nih.gov/8996185/','Full primary paper checked; human dopamine Ki in Table 1; native-tissue IC50 in Table 2'),
 'S4':('de Greef et al. 2011','Dopamine D2 occupancy as a biomarker for antipsychotics','https://pmc.ncbi.nlm.nih.gov/articles/PMC3032087/','Primary pooled PK/PET modeling; Tables I and III; not independent of constituent PET reports'),
 'S5':('Vernaleken et al. 2004','High striatal occupancy of D2-like dopamine receptors by amisulpride','https://doi.org/10.1017/S1461145704004353','Full primary PET report Table 2; fitted Emax and half-Emax EC50 must be retained together'),
 'S6':('Kapur et al. 1997','The relationship between D2 receptor occupancy and plasma levels on low dose oral haloperidol','https://pubmed.ncbi.nlm.nih.gov/9201802/','Primary human PET/plasma study; n=12'),
 'S7':('Fitzgerald et al. 2000','Predicting haloperidol occupancy of central dopamine D2 receptors from plasma levels','https://pubmed.ncbi.nlm.nih.gov/10789875/','Primary prospective study; published equation uses ED50=0.40; n=21; earlier PET sources may overlap pooled models'),
 'S8':('Holley et al. 1983','Haloperidol kinetics after oral and intravenous doses','https://pubmed.ncbi.nlm.nih.gov/6831826/','Primary oral/IV study; multicompartment disposition'),
 'S9':('Chang et al. 1992','Pharmacokinetics of haloperidol and reduced haloperidol in Chinese schizophrenic patients','https://pubmed.ncbi.nlm.nih.gov/1579624/','Primary small oral/IV study; three-compartment disposition'),
 'S10':('Yun et al. 2005','Pharmacokinetics and bioequivalence of haloperidol tablet','https://pubmed.ncbi.nlm.nih.gov/15918525/','Primary 5-mg oral crossover study in 24 Korean volunteers; use Cmax and AUC units only; abstract CL/V units require clarification'),
 'S11':('Ablordeppey et al. 2008','Identification of a butyrophenone analog as a potential atypical antipsychotic agent','https://pmc.ncbi.nlm.nih.gov/articles/PMC2664318/','Comparator values in Tables 2-3 are attributed to earlier Schmidt et al. reference 12b; source-traceable but not new independent measurements'),
 'S12':('Park et al. 2025 (online 2024)','Haloperidol inhibits 5-HT3 receptor-mediated currents in NCB-20 cells','https://pubmed.ncbi.nlm.nih.gov/39572369/','Functional noncompetitive inhibition; unsuitable for direct equilibrium Ki substitution'),
 'S13':('Kapur et al. 1998','5-HT2 and D2 receptor occupancy of olanzapine in schizophrenia: a PET investigation','https://doi.org/10.1176/ajp.155.7.921','Existing primary-source check of total-plasma D2 ED50=10.3 ng/mL; not a full CINV PK validation'),
 'S14':('Asenapine regulatory label 2017','SAPHRIS prescribing information section 12.3','https://www.accessdata.fda.gov/drugsatfda_docs/label/2017/022117s022lbl.pdf','Regulatory primary document; systemic IV CL and V must not be equated to apparent sublingual parameters'),
 'S15':('Hughes et al. 1976','The influence of various factors in the in vitro distribution of haloperidol in human blood','https://pubmed.ncbi.nlm.nih.gov/973962/','Primary plasma binding measurement'),
 'S16':('Amisulpride product information','Amisulpride 50 mg tablets SmPC section 5.2','https://www.medicines.org.uk/emc/product/548/smpc','Regulatory product information; oral and intravenous disposition must remain distinct')}

def run(output):
    output=Path(output)
    if output.exists() and any(output.iterdir()):raise FileExistsError('Output directory must be empty')
    output.mkdir(parents=True,exist_ok=True)
    rows=[]
    def add(drug,parameter,value,relation,kind,species,source,location,status,confidence,note,legacy=np.nan,units='nM'):
        rows.append(dict(drug=drug,parameter=parameter,legacy_value=legacy,source_value=value,relation=relation,source_parameter_type=kind,units=units,species=species,source_id=source,source_url=SOURCES[source][2] if source else '',location=location,evidence_status=status,confidence=confidence,qualification_note=note,clinical_qualified=False))
    old=lambda d,r:KI[d][RECEPTORS.index(r)] if d in KI else np.nan
    vals={'D2':11,'D3':16,'5HT2A':2.5,'5HT2C':29,'5HT3':57,'H1':7,'M1':1.9,'alpha1':19}
    for r,v in vals.items():
        table='Table '+({'D2':'1','D3':'1','5HT2A':'2','5HT2C':'2','5HT3':'2','H1':'4','M1':'3','alpha1':'4'}[r])
        add('olanzapine',r,v,'=','Ki','rat tissue or cloned receptors; assay-specific species not harmonized','S1',table,'exact_point_match' if v==old('olanzapine',r) else 'different_numeric_source', 'moderate','Accessible author-reported assay value. alpha1 is family-level; source set is not a uniform human receptor panel.',old('olanzapine',r))
    pki={'D2':8.9,'D3':9.4,'5HT2A':10.2,'5HT2C':10.5,'H1':9.,'alpha1':8.9}
    for r in RECEPTORS:
        if r in pki:
            add('asenapine',r,10**(9-pki[r]),'approximately','Ki derived from rounded pKi','human cloned','S2','Abstract; binding pKi','rounded_primary_support','moderate','Reported pKi has one decimal; conversion is not a more precise affinity estimate. Family/subtype details require full table.',old('asenapine',r))
        elif r=='M1':add('asenapine',r,10000,'>=','Ki lower bound from pKi<=5','human cloned muscarinic family','S2','Abstract; muscarinic limit','censored_primary_support','moderate','A family-level lower bound; does not verify the legacy finite value 8130.',old('asenapine',r))
        else:add('asenapine',r,np.nan,'unresolved','Ki','unresolved','','','unresolved','low','No quantitative 5HT3 affinity recovered from the primary abstract; legacy 10000 is not an experimental bound.',old('asenapine',r))
    ami={'D2':(2.8,'=','Ki','human cloned','Table 1'),'D3':(3.2,'=','Ki','human cloned','Table 1'),'5HT2A':(2000,'=','binding IC50','rat cerebral cortex','Table 2'),'5HT2C':(10000,'>','binding IC50','pig choroid plexus','Table 2'),'5HT3':(10000,'>','binding IC50','rat cerebral cortex','Table 2'),'H1':(10000,'>','binding IC50','guinea pig cerebellum','Table 2'),'M1':(100000,'>','binding IC50; non-subtyped muscarinic M','rat cortex','Table 2'),'alpha1':(7100,'=','binding IC50; alpha1A','native tissue; subtype-specific','Table 2')}
    for r,(v,rel,k,sp,loc) in ami.items():
        add('amisulpride',r,v,rel,k,sp,'S3',loc,'exact_point_match' if k=='Ki' else 'incompatible_assay_or_subtype','high' if k=='Ki' else 'moderate','Table 2 is in micromolar and reports IC50, not Ki. Muscarinic M is not M1; no direct substitution or human Ki censoring bound is justified.' if k!='Ki' else 'Primary human Ki verified; D2 2.8 +/-0.4, D3 3.2 +/-0.3 nM; n=7.',old('amisulpride',r))
    hal={'D2':(1.,'=','S1','Table 1'),'D3':(5.,'=','S1','Table 1'),'5HT2A':(58.,'=','S1','Table 2'),'5HT2C':(12375.,'=','S1','Table 2'),'5HT3':(1000.,'>','S1','Table 2'),'H1':(3630.,'=','S1','Table 4'),'M1':(1475.,'=','S1','Table 3'),'alpha1':(46.,'=','S1','Table 4')}
    for r,(v,rel,s,loc) in hal.items():add('haloperidol',r,v,rel,'Ki','rat tissue or cloned receptors; not harmonized',s,loc,'source_point_or_bound','moderate','Alternative assay set differs from bridge H1=440 and M1=1600; retained as explicit source scenario. No clinical qualification.',np.nan)
    # PET anchors and Emax pairs are explicitly distinct from equilibrium affinities.
    for d,legacy,ec,em in [('olanzapine',10.3,5.29,.875),('asenapine',2.,.528,1.018),('haloperidol',np.nan,.532,.920)]:
        add(d,'D2_PET_EC50',ec,'=','half-Emax EC50','human PET/plasma','S4','Table III','different_definition_or_source','moderate',f'Published fitted Emax={em}; authors also evaluate Emax fixed to 1 after estimating EC50. These are alternative models, not interchangeable scalars.',legacy,'ng/mL')
        add(d,'D2_PET_Emax',em,'=','fitted Emax','human PET/plasma','S4','Table III','source_point','moderate','Asenapine fitted 1.018 exceeds physical 1; follow-up uses authors\' fixed-100% structural scenario, not this unconstrained maximum.',1.,'fraction')
    for region,ec,em in [('putamen',143.6,.957),('caudate',59.9,.901)]:
        add('amisulpride','D2_PET_EC50_'+region,ec,'=','half-Emax EC50','human PET/plasma','S5','Table 2','region_specific_source','moderate',f'Fit Emax={em}; half of fitted Emax, not 50% absolute occupancy. The 250-ng/mL legacy scalar is not verified by this table.',250.,'ng/mL')
        add('amisulpride','D2_PET_Emax_'+region,em,'=','fitted Emax','human PET/plasma','S5','Table 2','region_specific_source','moderate','Retain with corresponding half-Emax EC50; n=9 patients.',1.,'fraction')
    for v,s in [(.51,'S6'),(.4,'S7')]:add('haloperidol','D2_PET_ED50',v,'=','unit-Hill ED50','human PET/plasma',s,'Abstract','source_point','moderate','Alternative source equation; pooled 2011 source overlaps earlier data and is not independent validation.',np.nan,'ng/mL')
    for d,pars in {'olanzapine':{'ka':.54,'CL':20.6,'V':1121},'asenapine':{'ka':2.33,'CL':138.,'V':1070.,'Vp':1430.,'Q':65.3},'haloperidol':{'ka':.36,'CL':26.,'V':672.,'F':.6}}.items():
        for p,v in pars.items():add(d,'PK_'+p,v,'=','published population PK model','human','S4','Table I','published_alternative_pk','moderate','Olanzapine and asenapine CL and V are apparent (F-corrected). Haloperidol CL/V are systemic and F=0.6 is applied. Asenapine is two-compartment; transfer to CINV not verified.',PK.get(d,{}).get(p,np.nan),'1/h' if p=='ka' else 'L/h' if p in ['CL','Q'] else 'fraction' if p=='F' else 'L')
    for d in ['olanzapine','asenapine','amisulpride','haloperidol']:
        for p in ['ka','CL','V','tlag','fu']:
            if any(r['drug']==d and r['parameter']=='PK_'+p for r in rows) or (p=='fu' and d in ['asenapine','amisulpride','haloperidol']):continue
            add(d,'PK_'+p,np.nan,'unresolved','PK parameter','human','','','unresolved','low','Legacy assumption retained only for conditional scenarios; direct value/route basis has not been qualified.',PK.get(d,{}).get(p,np.nan),'fraction' if p=='fu' else 'h' if p=='tlag' else '1/h' if p=='ka' else 'L/h' if p=='CL' else 'L')
    add('asenapine','PK_fu',.05,'=','plasma unbound fraction','human','S14','Section 12.3','regulatory_support','moderate','95% bound supports fu=0.05; does not establish brain partitioning.',.05,'fraction')
    add('amisulpride','PK_fu',.84,'=','plasma unbound fraction','human','S16','Section 5.2','regulatory_support','moderate','16% bound; oral product information differs from IV label and formulation; no universal value assumed.',.84,'fraction')
    add('haloperidol','PK_fu',.104,'=','plasma unbound fraction','human in-vitro plasma','S15','Abstract','primary_support','moderate','89.6% bound; does not identify unbound brain/plasma partitioning.',.104,'fraction')
    result=pd.DataFrame(rows);result.to_csv(output/'parameter_source_audit.csv',index=False)
    pd.DataFrame([dict(source_id=k,citation=v[0],title=v[1],url=v[2],scope=v[3],accessed='2026-10-31') for k,v in SOURCES.items()]).to_csv(output/'source_ledger.csv',index=False)
    counts=result.groupby(['drug','evidence_status']).size().rename('entries').reset_index();counts.to_csv(output/'source_audit_summary.csv',index=False)
    return result
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args()
    print(run(args.output).groupby('drug').size().to_string())
