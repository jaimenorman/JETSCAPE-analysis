#!/usr/bin/env python3

"""
  Class to analyze a single JETSCAPE parquet output file,
  and write out a new parquet file containing calculated observables

  This analysis performs studies related a D-jet/charm correlation analysis

  Author: Jaime Norman
  class based on analyze_events_STAT.py
  """

from __future__ import print_function

# General
import sys
import os
import argparse
import yaml
import numpy as np
import random
import math
from collections import defaultdict
from pathlib import Path

# Fastjet via python (from external library heppy)
import fjcontrib
import fjext
import fastjet as fj

import ROOT

sys.path.append('.')
from jetscape_analysis.analysis import analyze_events_base_STAT

################################################################
class AnalyzeJetscapeEvents_STAT(analyze_events_base_STAT.AnalyzeJetscapeEvents_BaseSTAT):

    # ---------------------------------------------------------------
    # Constructor
    # ---------------------------------------------------------------
    def __init__(self, config_file='', input_file='', output_dir='', **kwargs):
        super(AnalyzeJetscapeEvents_STAT, self).__init__(config_file=config_file,
                                                         input_file=input_file,
                                                         output_dir=output_dir,
                                                         **kwargs)
        # Initialize config file
        self.initialize_user_config()
        self.is_analyse_hadrons = True
        if "final_state_partons" in input_file:
            self.is_analyse_hadrons = False

        print(self)

    # ---------------------------------------------------------------
    # Initialize config file into class members
    # ---------------------------------------------------------------
    def initialize_user_config(self):

        # Read config file
        with open(self.config_file, 'r') as stream:
            config = yaml.safe_load(stream)

        self.sqrts = config['sqrt_s']
        # Update the output_file to contain the labeling in the final_state_hadrons file.
        # We use this naming convention as the flag for whether we should attempt to rename it.
        self.output_file = f'observables'
        if "final_state_hadrons" in self.input_file_hadrons:
            self.output_file = f'observables_hadrons'
            _input_filename = Path(self.input_file_hadrons).name
            # The filename will be something like "observables_0000_00.parquet", assuming
            # that the original name was "observables"
            self.output_file = _input_filename.replace("final_state_hadrons", self.output_file)
        # do the same for final state parton file if running on this
        if "final_state_partons" in self.input_file_hadrons:
            self.output_file = f'observables_partons'
            _input_filename = Path(self.input_file_hadrons).name
            self.output_file = _input_filename.replace("final_state_partons", self.output_file)

        # Load observable blocks

        # General jet finding parameters
        self.jet_R = config['jet_R']
        self.min_jet_pt = config['min_jet_pt']
        self.max_jet_y = config['max_jet_y']

        # D jet parameters
        self.jet_bins = config['jet_bins']
        self.D_bins = config['D_bins']

        # If AA, set different options for hole subtraction treatment
        if self.is_AA:
            self.jet_collection_labels = config['jet_collection_labels']
        else:
            self.jet_collection_labels = ['']

    # ---------------------------------------------------------------
    # Initialize output objects
    # ---------------------------------------------------------------
    def initialize_user_output_objects(self):

        # PtHat
        hname = 'hPtHatFractionChHadronPt'
        h = ROOT.TH2F(hname, hname, 16, 0, 4, 400, 0 , 100)
        h.Sumw2()
        setattr(self, hname, h)

        # Hadron histograms
        hname = 'hChHadronPt'
        h = ROOT.TH1F(hname, hname, 100, 0, 100)
        h.Sumw2()
        setattr(self, hname, h)

        hname = 'hPtHat'
        h = ROOT.TH1F(hname, hname, 100, 0, 500)
        h.Sumw2()
        setattr(self, hname, h)

        hname = 'hPtHatNoWeight'
        h = ROOT.TH1F(hname, hname, 100, 0, 500)
        h.Sumw2()
        setattr(self, hname, h)

        hname = 'hPtDphiDcharm'
        h = ROOT.TH2F(hname, hname, 40, 0, 40, 20, 0, 180)
        h.Sumw2()
        setattr(self, hname, h)

        hname = 'hPtDPtCharmDphiDcharm'
        h = ROOT.TH3F(hname, hname, 40, 0, 40, 40, 0, 40, 20, 0, 180)
        h.Sumw2()
        setattr(self, hname, h)

        for jet_collection_label in self.jet_collection_labels:
            for jetR in self.jet_R:

                hname = f'hNjets_{jetR}{jet_collection_label}'
                h = ROOT.TH1F(hname, hname, 101,-0.5,100.5)
                h.Sumw2()
                setattr(self, hname, h)
                hname = f'hNjetsSelected_{jetR}{jet_collection_label}'
                h = ROOT.TH1F(hname, hname, 101,-0.5,100.5)
                h.Sumw2()
                setattr(self, hname, h)

                hname = f'hJetInfo_{jetR}{jet_collection_label}'
                nbins = (len(self.jet_bins)-1)*2
                h = ROOT.TH1F(hname, hname, nbins,0.5,nbins+0.5)
                h.Sumw2()
                for i, (jet_pt_min, jet_pt_max) in enumerate(zip(self.jet_bins, self.jet_bins[1:])):
                    h.GetXaxis().SetBinLabel(2*i+1,f'N jets {jet_pt_min}-{jet_pt_max} GeV/c')
                    h.GetXaxis().SetBinLabel(2*i+2,f'N charm jets {jet_pt_min}-{jet_pt_max} GeV/c')
                setattr(self, hname, h)

                for D_pt_min, D_pt_max in zip(self.D_bins, self.D_bins[1:]):
                    hname = f'hJetInfo_Triggered_D_{D_pt_min}_{D_pt_max}_{jetR}{jet_collection_label}'
                    nbins = (len(self.jet_bins)-1)*2
                    h = ROOT.TH1F(hname, hname, nbins,0.5,nbins+0.5)
                    h.Sumw2()
                    for i, (jet_pt_min, jet_pt_max) in enumerate(zip(self.jet_bins, self.jet_bins[1:])):
                        h.GetXaxis().SetBinLabel(2*i+1,f'N jets {jet_pt_min}-{jet_pt_max} GeV/c')
                        h.GetXaxis().SetBinLabel(2*i+2,f'N charm jets {jet_pt_min}-{jet_pt_max} GeV/c')
                    setattr(self, hname, h)

                hname = f'hJetPt_{jetR}{jet_collection_label}'
                h = ROOT.TH1F(hname, hname, 100,0,100)
                h.Sumw2()
                setattr(self, hname, h)

                hname = f'hJetPt_withCharm_{jetR}{jet_collection_label}'
                h = ROOT.TH1F(hname, hname, 100,0,100)
                h.Sumw2()
                setattr(self, hname, h)

                hname = f'hDphiJetPt_{jetR}{jet_collection_label}'
                h = ROOT.TH2F(hname, hname, 20,0,180,100,0,100)
                h.Sumw2()
                setattr(self, hname, h)

                hname = f'hDphiJetPtDPt_{jetR}{jet_collection_label}'
                h = ROOT.TH3F(hname, hname, 20,0,180,100,0,100, 100,0,100)
                h.Sumw2()
                setattr(self, hname, h)

                hname = f'hDphiJetPt_withCharm_{jetR}{jet_collection_label}'
                h = ROOT.TH2F(hname, hname, 20,0,180,100,0,100)
                h.Sumw2()
                setattr(self, hname, h)

                hname = f'hDphiJetPtDPt_withCharm_{jetR}{jet_collection_label}'
                h = ROOT.TH3F(hname, hname, 20,0,180,100,0,100, 100,0,100)
                h.Sumw2()
                setattr(self, hname, h)

                hname = f'hJetPtDPt_{jetR}{jet_collection_label}'
                h = ROOT.TH2F(hname, hname, 100,0,100,100,0,100)
                h.Sumw2()
                setattr(self, hname, h)

                hname = f'hJetPtDPt_withCharm_{jetR}{jet_collection_label}'
                h = ROOT.TH2F(hname, hname, 100,0,100,100,0,100)
                h.Sumw2()
                setattr(self, hname, h)

                hname = f'hVertexXPtJetRotate_{jetR}{jet_collection_label}'
                h = ROOT.TH2F(hname, hname, 201,-20.05, 20.05, 150,0,300)
                h.Sumw2()
                setattr(self, hname, h)


    # ---------------------------------------------------------------
    # Analyze a single event -- fill user-defined output objects
    # ---------------------------------------------------------------
    def analyze_event(self, event):

        # Initialize a dictionary that will store a list of calculated values for each output observable
        self.observable_dict_event = defaultdict(list)

        # Create list of fastjet::PseudoJets (separately for jet shower particles and holes)
        fj_hadrons_positive, pid_hadrons_positive = self.fill_fastjet_constituents(event, select_status='+')
        fj_hadrons_negative, pid_hadrons_negative = self.fill_fastjet_constituents(event, select_status='-')

        # Create list of charged particles
        fj_hadrons_positive_charged, pid_hadrons_positive_charged = self.fill_fastjet_constituents(event, select_status='+',
                                                                     select_charged=True)
        fj_hadrons_negative_charged, pid_hadrons_negative_charged = self.fill_fastjet_constituents(event, select_status='-',
                                                                     select_charged=True)
        # Create list of partons (positive plus negative)
        fj_partons, pid_partons = self.fill_fastjet_constituents(event)

        hadrons, pid_hadrons= self.fill_fastjet_constituents(event)

       # Fill jet observables
        for jet_collection_label in self.jet_collection_labels:
            # If constituent subtraction, subtract the event (with rho determined from holes) -- we can then neglect the holes
            if jet_collection_label == '_constituent_subtraction':
                self.bge_rho.set_particles(fj_hadrons_negative)
                hadrons_positive = self.constituent_subtractor.subtract_event(fj_hadrons_positive)
                hadrons_negative = None

                self.bge_rho.set_particles(fj_hadrons_negative_charged)
                hadrons_positive_charged = self.constituent_subtractor.subtract_event(fj_hadrons_positive_charged)
                hadrons_negative_charged = None

            # For shower_recoil and negative_recombiner cases, keep both positive and negative hadrons
            else:
                hadrons_positive = fj_hadrons_positive
                hadrons_negative = fj_hadrons_negative
                hadrons_positive_charged = fj_hadrons_positive_charged
                hadrons_negative_charged = fj_hadrons_negative_charged

        self.fill_histograms(hadrons, pid_hadrons, event,
                                       hadrons_positive, hadrons_negative,
                                       hadrons_positive_charged, hadrons_negative_charged,
                                       pid_hadrons_positive, pid_hadrons_negative,
                                       pid_hadrons_positive_charged, pid_hadrons_negative_charged,
                                       jet_collection_label=jet_collection_label)

        # in case we want to analyse parton-level later, something like this can be done...
        #if self.is_analyse_hadrons == True: 
        #    self.fill_histograms(fj_hadrons_positive_charged, pid_hadrons_positive_charged, event)
        #else:
        #    self.fill_histograms(fj_partons, pid_partons, event)



    # ---------------------------------------------------------------
    # Fill all histograms relating to trigger charm hadron and recoiling jet
    # ---------------------------------------------------------------
    def fill_histograms(self, hadrons, pids, event, # just hadrons
                             hadrons_positive, hadrons_negative, # jets 
                             hadrons_positive_charged, hadrons_negative_charged,
                             pid_hadrons_positive, pid_hadrons_negative,
                             pid_hadrons_positive_charged, pid_hadrons_negative_charged,
                             jet_collection_label=''):

        ev_weight = event.event_weight
        pt_hat = event.pt_hat

        getattr(self, 'hPtHat').Fill(pt_hat, ev_weight) 
        getattr(self, 'hPtHatNoWeight').Fill(pt_hat) 
    
        trigger_array_D = []
        N_array_D = []
        # Loop through hadrons
        for i, hadron in enumerate(hadrons):

            pdg = abs(pids[i])
            if pdg == 421:
                # found D0 trigger, add to array
                trigger_array_D.append(hadron)
                N_array_D.append(i)

        if len(trigger_array_D) > 0:

            trig_sel = random.randrange(len(trigger_array_D))
            trigger = trigger_array_D[trig_sel]
            i = N_array_D[trig_sel]
            #print('n selected = ', trig_sel, ' i = ', i)
            # Fill some basic hadron info
            pt = trigger.pt()
            px = trigger.px()
            py = trigger.py()
            pdg = abs(pids[i])
            #print('trigger = ', pids[i], 'pt = ', pt)
            #print('px = ', px,' py = ', py, ' pid = ',pdg)

            getattr(self, 'hPtHatFractionChHadronPt').Fill(pt/pt_hat,pt,ev_weight) 
            getattr(self, 'hChHadronPt').Fill(pt, ev_weight) 

            D_vec = [px, py]

            for j, hadron_corr in enumerate(hadrons):
                pdg_corr = abs(pids[j])
                charm_corr = is_charm_hadron(pdg_corr)
                if charm_corr and i != j :
                    pt_corr = hadron_corr.pt()
                    px_corr = hadron_corr.px()
                    py_corr = hadron_corr.py()
                    charm_vec = [px_corr, py_corr]
                    angle_D_charm = np.degrees(angle_between(D_vec, charm_vec))
                    # print('angle between ',pdg,' and ',pdg_corr, ' = ', angle_D_charm)
                    getattr(self, 'hPtDphiDcharm').Fill(pt, angle_D_charm, ev_weight)
                    getattr(self, 'hPtDPtCharmDphiDcharm').Fill(pt, pt_corr, angle_D_charm, ev_weight)

        # -------- 
        # jets
        # --------

        # Set the appropriate lists of hadrons to input to the jet finding
        if jet_collection_label in ['', '_shower_recoil', '_constituent_subtraction']:
            hadrons_for_jet_finding = hadrons_positive
            hadrons_for_jet_finding_charged = hadrons_positive_charged
            pid_for_jet_finding = pid_hadrons_positive
        elif jet_collection_label in ['_negative_recombiner']:
            hadrons_for_jet_finding = list(hadrons_positive) + list(hadrons_negative)
            hadrons_for_jet_finding_charged = list(hadrons_positive_charged) + list(hadrons_negative_charged)
            pid_for_jet_finding = list(pid_hadrons_positive) + list(pid_hadrons_negative)

        #print('hadrons for JF size = ',hadrons_for_jet_finding.size())
        # Loop through specified jet R
        for jetR in self.jet_R:

            # Set jet definition and a jet selector
            jet_def = fj.JetDefinition(fj.antikt_algorithm, jetR)
            if jet_collection_label in ['_negative_recombiner']:
                recombiner = fjext.NegativeEnergyRecombiner()
                jet_def.set_recombiner(recombiner)
            jet_selector = fj.SelectorPtMin(self.min_jet_pt) & fj.SelectorAbsRapMax(self.max_jet_y)


            # Fill jets
            cs = fj.ClusterSequence(hadrons_for_jet_finding, jet_def)
            jets = fj.sorted_by_pt(cs.inclusive_jets())
            jets_selected = jet_selector(jets)

            hname = f'hNjets_{jetR}{jet_collection_label}'
            getattr(self, hname).Fill(len(jets)) 
            hname = f'hNjetsSelected_{jetR}{jet_collection_label}'
            getattr(self, hname).Fill(len(jets_selected)) 

            # loop over jets
            for jet in jets_selected:

                #   For the shower+recoil case, we need to subtract the hole pt
                #   For the negative recombiner case, we do not need to adjust the pt, but we want to keep track of the holes
                holes_in_jet = []
                if jet_collection_label in ['_shower_recoil', '_negative_recombiner']:
                    for hadron in hadrons_negative:
                        if jet.delta_R(hadron) < jetR:
                            holes_in_jet.append(hadron)
    
                # Correct the pt of the jet, if applicable
                # For pp or negative recombiner or constituent subtraction case, we do not need to adjust the pt
                # For the shower+recoil case, we need to subtract the hole pt
                if jet_collection_label in ['', '_negative_recombiner', '_constituent_subtraction']:
                    jet_pt = jet_pt_uncorrected = jet.pt()
                    jet_px = jet_px_uncorrected = jet.px()
                    jet_py = jet_py_uncorrected = jet.py()
                elif jet_collection_label in ['_shower_recoil']:
                    negative_pt = 0.
                    negative_px = 0.
                    negative_py = 0.
                    for hadron in holes_in_jet:
                        negative_pt += hadron.pt()
                        negative_px += hadron.px()
                        negative_py += hadron.py()
                    jet_pt_uncorrected = jet.pt()               # uncorrected pt: shower+recoil
                    jet_px_uncorrected = jet.px()               # uncorrected pt: shower+recoil
                    jet_py_uncorrected = jet.py()               # uncorrected pt: shower+recoil
                    jet_pt = jet_pt_uncorrected - negative_pt   # corrected pt: shower+recoil-holes
                    jet_px = jet_px_uncorrected - negative_px   # corrected pt: shower+recoil-holes
                    jet_py = jet_py_uncorrected - negative_py   # corrected pt: shower+recoil-holes
                    jet_pt_uncorrected = jet.pt()               # uncorrected pt: shower+recoil


                # loop over jet constituents - loop over all hadrons
                hadron_pt_sum = 0.
                is_charm_in_jet = False
                for i, hadron in enumerate(hadrons_for_jet_finding):
                    if jet.delta_R(hadron) < jetR: # hadron is within current jet 
                        pdg = abs(pid_for_jet_finding[i])
                        hadron_pt = hadron.pt()
                        hadron_py = hadron.py()
                        hadron_px = hadron.px()
                        #print('constituent for jet with pT = ', jet_pt, ' - pdg = ', pdg, ' hadron pT = ', hadron_pt)
                        hadron_pt_sum += hadron_pt
                        if is_charm_hadron(pdg):
                            is_charm_in_jet = True
                #print('jet R = ', jetR, ' hadron pT sum = ', hadron_pt_sum, ' jet pT = ', jet_pt, 'is charm = ' ,is_charm_in_jet)

                hname = f'hJetPt_{jetR}{jet_collection_label}'
                getattr(self, hname).Fill(jet_pt) 

                hname = f'hJetInfo_{jetR}{jet_collection_label}'
                for i, (jet_pt_min, jet_pt_max) in enumerate(zip(self.jet_bins, self.jet_bins[1:])):
                    if jet_pt > jet_pt_min and jet_pt < jet_pt_max:
                        getattr(self, hname).Fill(2*i+1) 

                if is_charm_in_jet:
                    hname = f'hJetPt_withCharm_{jetR}{jet_collection_label}'
                    getattr(self, hname).Fill(jet_pt) 
                    hname = f'hJetInfo_{jetR}{jet_collection_label}'
                    for i, (jet_pt_min, jet_pt_max) in enumerate(zip(self.jet_bins, self.jet_bins[1:])):
                        if jet_pt > jet_pt_min and jet_pt < jet_pt_max:
                            getattr(self, hname).Fill(2*i+2) 

                # D triggered jet
                if len(trigger_array_D) > 0:
                    jet_vec_xy = [jet_px, jet_py]
                    d_phi_D_jet = np.degrees(angle_between(D_vec, jet_vec_xy))

                    hname = f'hDphiJetPt_{jetR}{jet_collection_label}'
                    getattr(self, hname).Fill(d_phi_D_jet, jet_pt) 
                    hname = f'hDphiJetPtDPt_{jetR}{jet_collection_label}'
                    getattr(self, hname).Fill(d_phi_D_jet, jet_pt, pt) 
                    hname = f'hJetPtDPt_{jetR}{jet_collection_label}'
                    if d_phi_D_jet > 90: 
                        getattr(self, hname).Fill(jet_pt, pt) 
                    #print('trig pt = ', pt,' jet pt = ', jet_pt, ' dphi = ',d_phi_D_jet)
                    if is_charm_in_jet:
                        hname = f'hDphiJetPt_withCharm_{jetR}{jet_collection_label}'
                        getattr(self, hname).Fill(d_phi_D_jet, jet_pt) 
                        hname = f'hDphiJetPtDPt_withCharm_{jetR}{jet_collection_label}'
                        getattr(self, hname).Fill(d_phi_D_jet, jet_pt, pt) 
                        hname = f'hJetPtDPt_withCharm_{jetR}{jet_collection_label}'
                        if d_phi_D_jet > 90: 
                            getattr(self, hname).Fill(jet_pt, pt) 

                    # look at back-to-back jets
                    if d_phi_D_jet > 90: 

                        for D_pt_min, D_pt_max in zip(self.D_bins, self.D_bins[1:]):
                            hname = f'hJetInfo_Triggered_D_{D_pt_min}_{D_pt_max}_{jetR}{jet_collection_label}'
                            if pt > D_pt_min and pt < D_pt_max:
                                for i, (jet_pt_min, jet_pt_max) in enumerate(zip(self.jet_bins, self.jet_bins[1:])):
                                    if jet_pt > jet_pt_min and jet_pt < jet_pt_max:
                                        getattr(self, hname).Fill(2*i+1) 
                                        if is_charm_in_jet:
                                            getattr(self, hname).Fill(2*i+2) 

def unit_vector(vector):
    """Returns the unit vector of the vector."""
    norm = np.linalg.norm(vector)
    if norm == 0:
        return np.zeros_like(vector)
    return vector / norm

def angle_between(v1, v2):
    """Returns the angle between two vectors in radians."""
    v1_u = unit_vector(v1)
    v2_u = unit_vector(v2)
    cos_theta = np.clip(np.dot(v1_u, v2_u), -1.0, 1.0)
    return np.arccos(cos_theta)

    # ---------------------------------------------------------------
    # Compute electric charge from pid
    # ---------------------------------------------------------------

def charge(self, pid):

    if pid in [11, 13, -211, -321, -2212, -3222, 3112, 3312, 3334]:
        return -1.
    elif pid in [-11, -13, 211, 321, 2212, 3222, -3112, -3312, -3334]:
        return 1.
    elif pid in [22, 111, 2112]:
        return 0.
    else:
        sys.exit(f'failed to compute charge of pid {pid}')

def is_charm_hadron(pid):

    # check if hadron is a D+ (411), D0 (421), Ds+ (431), 
    #                      Lambda_c (4122), Xi_c0 (4132), Xi_c+ (4232), Omega_c0 (4332)
    #                      or J/psi (443)

    if pid in [411, 421, 431, 4122, 4132, 4232, 443, 4332]:
        return True
    else:
        return False

##################################################################
if __name__ == "__main__":
    # Define arguments
    parser = argparse.ArgumentParser(description="Generate JETSCAPE events")
    parser.add_argument(
        "-c",
        "--configFile",
        action="store",
        type=str,
        metavar="configFile",
        default="/home/jetscape-user/JETSCAPE-analysis/config/jetscapeAnalysisConfig.yaml",
        help="Path of config file for analysis",
    )
    parser.add_argument(
        "-i",
        "--inputFile",
        action="store",
        type=str,
        metavar="inputDir",
        default="/home/jetscape-user/JETSCAPE-analysis/test.out",
        help="Input directory containing JETSCAPE output files",
    )
    parser.add_argument(
        "-o",
        "--outputDir",
        action="store",
        type=str,
        metavar="outputDir",
        default="/home/jetscape-user/JETSCAPE-analysis/TestOutput",
        help="Output directory for output to be written to",
    )

    # Parse the arguments
    args = parser.parse_args()

    # If invalid configFile is given, exit
    if not os.path.exists(args.configFile):
        print('File "{0}" does not exist! Exiting!'.format(args.configFile))
        sys.exit(0)

    # If invalid inputDir is given, exit
    if not os.path.exists(args.inputFile):
        print('File "{0}" does not exist! Exiting!'.format(args.inputFile))
        sys.exit(0)

    analysis = AnalyzeJetscapeEvents_STAT(config_file=args.configFile, input_file=args.inputFile, output_dir=args.outputDir)
    analysis.analyze_jetscape_events()
