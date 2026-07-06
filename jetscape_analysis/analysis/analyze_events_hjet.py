#!/usr/bin/env python3

"""
  Class to analyze a single JETSCAPE parquet output file,
  and write out a new parquet file containing calculated observables

  This analysis performs studies related the recoil jet analysis to study
  the surface bias of jet and hadron production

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
        if "final_state_hadrons" in self.input_file_hadrons:
            self.output_file = f'observables_hadrons'
            _input_filename = Path(self.input_file_hadrons).name
            # The filename will be something like "observables_0000_00.parquet", assuming
            # that the original name was "observables"
            self.output_file = _input_filename.replace("final_state_hadrons", self.output_file)
            #print(f'Updated output_file name to "{self.output_file}" in order to add identifying indices.')
        # do the same for final state parton file if running on this
        if "final_state_partons" in self.input_file_hadrons:
            self.output_file = f'observables_partons'
            _input_filename = Path(self.input_file_hadrons).name
            self.output_file = _input_filename.replace("final_state_partons", self.output_file)

        # Load observable blocks
        self.semi_inclusive_chjet_observables = {}
        if 'semi_inclusive_chjet' in config:
            self.semi_inclusive_chjet_observables = config['semi_inclusive_chjet']

        # pt hat selection
        self.frac_hadron_pt_hat = config['frac_hadron_pt_hat']
        self.frac_jet_pt_hat = config['frac_jet_pt_hat']

        # General jet finding parameters
        self.jet_R = config['jet_R']
        self.min_jet_pt = config['min_jet_pt']
        self.max_jet_y = config['max_jet_y']
#        self.low_trigger_range = config['low_trigger_range']
#        self.high_trigger_range = config['high_trigger_range']
        self.low_trigger_range = self.semi_inclusive_chjet_observables['IAA_alice']['low_trigger_range']
        self.high_trigger_range = self.semi_inclusive_chjet_observables['IAA_alice']['high_trigger_range']

        # If AA, set different options for hole subtraction treatment
        if self.is_AA:
            self.jet_collection_labels = config['jet_collection_labels']
        else:
            self.jet_collection_labels = ['']
        self.jet_types = ['_full','_charged']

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

        hname = 'hVertexX'
        h = ROOT.TH1F(hname, hname, 201, -20.05, 20.05)
        h.Sumw2()
        setattr(self, hname, h)

        hname = 'hVertexY'
        h = ROOT.TH1F(hname, hname, 201, -20.05, 20.05)
        h.Sumw2()
        setattr(self, hname, h)

        hname = 'hVertexXY'
        h = ROOT.TH2F(hname, hname, 201, -20.05, 20.05, 201, -20.05, 20.05)
        h.Sumw2()
        setattr(self, hname, h)

        hname = 'hVertexXYHadron_5_10'
        h = ROOT.TH2F(hname, hname, 201, -20.05, 20.05, 201, -20.05, 20.05)
        h.Sumw2()
        setattr(self, hname, h)

        hname = 'hVertexXYHadronRotated_5_10'
        h = ROOT.TH2F(hname, hname, 201, -20.05, 20.05, 201, -20.05, 20.05)
        h.Sumw2()
        setattr(self, hname, h)

        hname = 'hVertexXYHadron_10_20'
        h = ROOT.TH2F(hname, hname, 201, -20.05, 20.05, 201, -20.05, 20.05)
        h.Sumw2()
        setattr(self, hname, h)

        hname = 'hVertexXYHadronRotated_10_20'
        h = ROOT.TH2F(hname, hname, 201, -20.05, 20.05, 201, -20.05, 20.05)
        h.Sumw2()
        setattr(self, hname, h)

        hname = 'hVertexXYHadron_20_30'
        h = ROOT.TH2F(hname, hname, 201, -20.05, 20.05, 201, -20.05, 20.05)
        h.Sumw2()
        setattr(self, hname, h)

        hname = 'hVertexXYHadronRotated_20_30'
        h = ROOT.TH2F(hname, hname, 201, -20.05, 20.05, 201, -20.05, 20.05)
        h.Sumw2()
        setattr(self, hname, h)

        hname = 'hMomentumXYRHIC'
        h = ROOT.TH2F(hname, hname, 160, -40, 40, 160, -40, 40)
        h.Sumw2()
        setattr(self, hname, h)

        hname = 'hMomentumXYLHC'
        h = ROOT.TH2F(hname, hname, 160, -160, 160, 160, -160, 160)
        h.Sumw2()
        setattr(self, hname, h)

        hname = 'hSumVertexXYPtHat'
        h = ROOT.TH2F(hname, hname, 100, 0, 20, 50,0,500)
        h.Sumw2()
        setattr(self, hname, h)

        hname = 'hSumVertexXYPtChHadron'
        h = ROOT.TH2F(hname, hname, 100, 0, 20, 50,0,100)
        h.Sumw2()
        setattr(self, hname, h)

        hname = 'hPtHatPtChHadron'
        h = ROOT.TH2F(hname, hname, 500, 0, 500, 200,0,100)
        h.Sumw2()
        setattr(self, hname, h)

        hname = 'hSumVertexXYPtHatPtChHadron'
        h = ROOT.TH3F(hname, hname, 100, 0, 20, 50, 0, 500, 50,0,100)
        h.Sumw2()
        setattr(self, hname, h)

        hname = 'hSumVertexXYPtChHadronDirected'
        h = ROOT.TH2F(hname, hname, 100, 0, 20, 50,0,100)
        h.Sumw2()
        setattr(self, hname, h)

        hname = 'hVertexXPtChHadronDirected'
        h = ROOT.TH2F(hname, hname, 101,-20.05, 20.05, 50,0,100)
        h.Sumw2()
        setattr(self, hname, h)

        hname = 'hVertexXPtChHadronRotate'
        h = ROOT.TH2F(hname, hname, 101,-20.05, 20.05, 50,0,100)
        h.Sumw2()
        setattr(self, hname, h)

        hname = 'hVertexXPtChHadronRotateAll'
        h = ROOT.TH2F(hname, hname, 201,-20.05, 20.05, 500,0,100)
        h.Sumw2()
        setattr(self, hname, h)

        for jet_collection_label in self.jet_collection_labels:
            for jetR in self.jet_R:
                for jet_type in self.jet_types:
                    hname = f'hVertexXPtJetRotate_{jetR}{jet_collection_label}{jet_type}'
                    h = ROOT.TH2F(hname, hname, 201,-20.05, 20.05, 150,0,300)
                    h.Sumw2()
                    setattr(self, hname, h)
                    hname = f'hVertexXPtJetRotateAll_{jetR}{jet_collection_label}{jet_type}'
                    h = ROOT.TH2F(hname, hname, 201,-20.05, 20.05, 150,0,300)
                    h.Sumw2()
                    setattr(self, hname, h)
                    hname = f'hFragmentation_{jetR}{jet_collection_label}{jet_type}'
                    h = ROOT.TH2F(hname, hname, 60, 0, 300, 30, 0, 1)
                    h.Sumw2()
                    setattr(self, hname, h)
                    hname = f'hFragmentationLeading_{jetR}{jet_collection_label}{jet_type}'
                    h = ROOT.TH2F(hname, hname, 60, 0, 300, 30, 0, 1)
                    h.Sumw2()
                    setattr(self, hname, h)
                    hname = f'hFragmentationHadron_{jetR}{jet_collection_label}{jet_type}'
                    h = ROOT.TH2F(hname, hname, 60, 0, 300, 30, 0, 1)
                    h.Sumw2()
                    setattr(self, hname, h)

        bins = np.array(self.low_trigger_range + self.high_trigger_range).astype(np.float64)
        hname = f'semi_inclusive_chjet_IAA_pt_alice_trigger_pt'
        h = ROOT.TH1F(hname, hname, 3, bins)
        h.Sumw2()
        setattr(self, hname, h)


        for jet_collection_label in self.jet_collection_labels:
            for jetR in self.jet_R:
                hname = f'semi_inclusive_chjet_IAA_pt_alice_R{jetR}_highTrigger{jet_collection_label}'
                h = ROOT.TH1F(hname, hname, 200, 0, 200)
                h.Sumw2()
                setattr(self, hname, h)
                hname = f'semi_inclusive_chjet_IAA_pt_alice_R{jetR}_highTrigger{jet_collection_label}_unsubtracted'
                h = ROOT.TH1F(hname, hname, 200, 0, 200)
                h.Sumw2()
                setattr(self, hname, h)
                hname = f'semi_inclusive_chjet_dphi_alice_R{jetR}_highTrigger{jet_collection_label}'
                h = ROOT.TH2F(hname, hname, 20, 0, 200, 100, 0, np.pi)
                h.Sumw2()
                setattr(self, hname, h)
                hname = f'semi_inclusive_chjet_IAA_pt_alice_R{jetR}_lowTrigger{jet_collection_label}'
                h = ROOT.TH1F(hname, hname, 200, 0, 200)
                h.Sumw2()
                setattr(self, hname, h)
                hname = f'semi_inclusive_chjet_IAA_pt_alice_R{jetR}_lowTrigger{jet_collection_label}_unsubtracted'
                h = ROOT.TH1F(hname, hname, 200, 0, 200)
                h.Sumw2()
                setattr(self, hname, h)
                hname = f'semi_inclusive_chjet_dphi_alice_R{jetR}_lowTrigger{jet_collection_label}'
                h = ROOT.TH2F(hname, hname, 20, 0, 200, 100, 0, np.pi)
                h.Sumw2()
                setattr(self, hname, h)



    # ---------------------------------------------------------------
    # Analyze a single event -- fill user-defined output objects
    # ---------------------------------------------------------------
    def analyze_event(self, event):

        # Initialize a dictionary that will store a list of calculated values for each output observable
        self.observable_dict_event = defaultdict(list)

        # hadrons = event.hadrons()
        # self.fill_hadron_histograms(hadrons)
        # print(event.__dict__)

        # Create list of fastjet::PseudoJets (separately for jet shower particles and holes)
        fj_hadrons_positive, pid_hadrons_positive = self.fill_fastjet_constituents(event, select_status='+')
        fj_hadrons_negative, pid_hadrons_negative = self.fill_fastjet_constituents(event, select_status='-')

        # Create list of charged particles
        fj_hadrons_positive_charged, pid_hadrons_positive_charged = self.fill_fastjet_constituents(event, select_status='+',
                                                                     select_charged=True)
        fj_hadrons_negative_charged, pid_hadrons_negative_charged = self.fill_fastjet_constituents(event, select_status='-',
                                                                     select_charged=True)
        # Create list of partons (positive plus negative)
        fj_partons_positive, pid_partons_positive = self.fill_fastjet_constituents(event, select_status='+')
        fj_partons_negative, pid_partons_negative = self.fill_fastjet_constituents(event, select_status='-')
        #print('n partons = ',fj_partons.size())
        #print('n hadrons = ',fj_hadrons_positive.size())
        #print('is analyse hadrons = ',self.is_analyse_hadrons)

        if self.is_analyse_hadrons == True: 
            self.fill_hadron_histograms_fj(fj_hadrons_positive_charged, event)
        else:
            self.fill_hadron_histograms_fj(fj_partons_positive, event)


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

            # Find jets and fill observables
            if self.is_analyse_hadrons == True: 
                self.find_jets_and_fill(event, hadrons_positive, hadrons_negative,
                                          hadrons_positive_charged, hadrons_negative_charged,
                                          pid_hadrons_positive, pid_hadrons_negative,
                                          pid_hadrons_positive_charged, pid_hadrons_negative_charged,
                                          jet_collection_label=jet_collection_label)
            else: 
                self.find_jets_and_fill(event, fj_partons_positive, fj_partons_negative,
                                          fj_partons_positive, fj_partons_negative,
                                          pid_partons_positive, pid_partons_negative,
                                          pid_partons_positive, pid_partons_negative,
                                          jet_collection_label=jet_collection_label)


    # ---------------------------------------------------------------
    # Fill hadron histograms
    # ---------------------------------------------------------------
    def fill_hadron_histograms(self, hadrons):
    
        # Loop through hadrons
        for hadron in hadrons:

            # Fill some basic hadron info
            pid = hadron.pid
            pt = hadron.momentum.pt()

            # Fill charged hadron histograms (pi+, K+, p+, Sigma+, Sigma-, Xi-, Omega-)
            if self.is_analyse_hadrons == True and abs(pid) in [211, 321, 2212, 3222, 3112, 3312, 3334]:
                getattr(self, 'hChHadronPt').Fill(pt, 1/pt) # Fill with weight 1/pt, to form 1/pt dN/dpt
            else:
                getattr(self, 'hChHadronPt').Fill(pt, 1/pt) # Fill with weight 1/pt, to form 1/pt dN/dpt

    # ---------------------------------------------------------------
    # Fill hadron histograms with fastjet hadrons
    # ---------------------------------------------------------------
    def fill_hadron_histograms_fj(self, hadrons, event):

        ev_weight = event.event_weight
        pt_hat = event.pt_hat
        vertex_x = event.vertex_x
        vertex_y = event.vertex_y
        vertex_xy_squared = np.sqrt(vertex_x*vertex_x + vertex_y*vertex_y)
        #angle_vertex_xy = np.arctan(vertex_y / vertex_x)
        #vertex_vec = np.array([vertex_x, vertex_y])
        vertex_vec = [vertex_x, vertex_y]
        x_vec = [1, 0]

        getattr(self, 'hPtHat').Fill(pt_hat, ev_weight) 
        getattr(self, 'hPtHatNoWeight').Fill(pt_hat) 
        getattr(self, 'hVertexX').Fill(vertex_x, ev_weight) 
        getattr(self, 'hVertexY').Fill(vertex_y, ev_weight) 
        getattr(self, 'hVertexXY').Fill(vertex_x, vertex_y, ev_weight) 
        #print('event pt_hat = ',pt_hat)
        #print('size hadrons = ',hadrons.size())

        max_angle = 10
    
        # Loop through hadrons
        for hadron in hadrons:

            # Fill some basic hadron info
            pt = hadron.pt()
            # reject pThat
            #print('in loop - pt = ',pt,' pt_hat = ',pt_hat)
            if pt > self.frac_hadron_pt_hat * pt_hat: 
                continue

            px = hadron.px()
            py = hadron.py()
            #p_vec = np.array([px, py])
            p_vec = [px, py]

            #angle_hadron_xy = np.arctan(py / px)
            #angle_vertex_hadron = angle_between(p_vec, vertex_vec) * 180 / np.pi
            #angle_vertex_hadron = py_ang(p_vec,vertex_vec) * 180 / np.pi
            angle_vertex_hadron = angle(p_vec,vertex_vec) * 180 / np.pi
            angle_x_hadron = angle(p_vec,x_vec) * 180 / np.pi

            #print('angle of vertex = ', angle_vertex_xy, ' angle of hadron = ',angle_hadron_xy, 'angle between hadron and vertex = ',angle_vertex_hadron)
            #print('angle between hadron and vertex = ',angle_vertex_hadron)

            # Fill charged hadron histograms (pi+, K+, p+, Sigma+, Sigma-, Xi-, Omega-)
            getattr(self, 'hPtHatFractionChHadronPt').Fill(pt/pt_hat,pt,ev_weight) 
            getattr(self, 'hChHadronPt').Fill(pt, ev_weight) 
            getattr(self, 'hSumVertexXYPtHat').Fill(vertex_xy_squared, pt_hat, ev_weight) 
            getattr(self, 'hSumVertexXYPtChHadron').Fill(vertex_xy_squared, pt, ev_weight) 
            getattr(self, 'hPtHatPtChHadron').Fill(pt_hat, pt, ev_weight) 
            getattr(self, 'hSumVertexXYPtHatPtChHadron').Fill(vertex_xy_squared,pt_hat, pt, ev_weight) 

            # hadron in momentum space
            getattr(self, 'hMomentumXYLHC').Fill(px, py, ev_weight) 
            getattr(self, 'hMomentumXYRHIC').Fill(px, py, ev_weight) 

            if angle_vertex_hadron < max_angle:
                getattr(self, 'hSumVertexXYPtChHadronDirected').Fill(vertex_xy_squared, pt, ev_weight) 
            if angle_x_hadron < max_angle and abs(vertex_y) < 2:
                getattr(self, 'hVertexXPtChHadronDirected').Fill(vertex_x, pt, ev_weight) 


            # rotate axes such that particle travelling parallel to x axis
            #if px > 0:
            #    px_rot = math.sqrt(px*px + py*py)
            #else:
            #    px_rot = -math.sqrt(px*px + py*py)

            #py_rot = 0.
            #angle_rot = math.atan(py/px)
            #vertex_x_rot = vertex_x * math.cos(angle_rot) + vertex_y * math.sin(angle_rot)
            #vertex_y_rot = -vertex_x * math.sin(angle_rot) + vertex_y * math.cos(angle_rot)

            px_rot, py_rot, vertex_x_rot, vertex_y_rot, angle_rot = rotate_axes(px, py, vertex_x, vertex_y)

            #print(' - non-rotated - px = ', px,' py = ',py,' vertex_x = ',vertex_x,' vertex_y = ', vertex_y)
            #print('     - rotated - px = ', px_rot,' py = ',py_rot, ' vertex_x = ',vertex_x_rot,' vertex_y = ', vertex_y_rot, ' angle_rot = ',angle_rot)
            #print('   - rotated 2 - px = ', px_rot_2,' py = ',py_rot_2, ' vertex_x = ',vertex_x_rot_2,' vertex_y = ', vertex_y_rot_2, ' angle_rot = ',angle_rot_2)
            if abs(vertex_y_rot) < 2:
                getattr(self, 'hVertexXPtChHadronRotate').Fill(vertex_x_rot, px_rot, ev_weight) 
            getattr(self, 'hVertexXPtChHadronRotateAll').Fill(vertex_x_rot, px_rot, ev_weight) 

            # vertex
            if pt > 5 and pt < 10:
                getattr(self, 'hVertexXYHadron_5_10').Fill(vertex_x, vertex_y, ev_weight) 
                getattr(self, 'hVertexXYHadronRotated_5_10').Fill(vertex_x_rot, vertex_y_rot, ev_weight) 
            if pt > 10 and pt < 20:
                getattr(self, 'hVertexXYHadron_10_20').Fill(vertex_x, vertex_y, ev_weight) 
                getattr(self, 'hVertexXYHadronRotated_10_20').Fill(vertex_x_rot, vertex_y_rot, ev_weight) 
            if pt > 20 and pt < 30:
                getattr(self, 'hVertexXYHadron_20_30').Fill(vertex_x, vertex_y, ev_weight) 
                getattr(self, 'hVertexXYHadronRotated_20_30').Fill(vertex_x_rot, vertex_y_rot, ev_weight) 

    # ---------------------------------------------------------------
    # Fill jet observables
    # For AA, we find three different collections of jets:
    #
    #   (1) Using shower+recoil particles, with constituent subtraction
    #        - No further hole subtraction necessary
    #
    #   (2) Using shower+recoil particles, using standard recombiner
    #       In this case, observable-specific hole subtraction necessary
    #       We consider three different classes of jet observables:
    #        (i) Jet pt-like observables -- subtract holes within R
    #        (ii) Additive substructure -- subtract holes within R
    #        (iii) Non-additive substructure -- correct the jet pt only
    #       We also save unsubtracted histograms for comparison.
    #
    #   (3) Using shower+recoil+hole particles, using negative recombiner
    #       In this case, observable-specific hole subtraction necessary
    #       We consider three different classes of jet observables:
    #        (i) Jet pt-like observables -- no further hole subtraction
    #        (ii) Additive substructure -- subtract holes within R
    #        (iii) Non-additive substructure -- we do no further hole subtraction
    # ---------------------------------------------------------------
    def find_jets_and_fill(self, event, hadrons_positive, hadrons_negative,
                             hadrons_positive_charged, hadrons_negative_charged,
                             pid_hadrons_positive, pid_hadrons_negative,
                             pid_hadrons_positive_charged, pid_hadrons_negative_charged,
                             jet_collection_label=''):


        # Set the appropriate lists of hadrons to input to the jet finding
        if jet_collection_label in ['', '_shower_recoil', '_constituent_subtraction']:
            hadrons_for_jet_finding = hadrons_positive
            hadrons_for_jet_finding_charged = hadrons_positive_charged
        elif jet_collection_label in ['_negative_recombiner']:
            hadrons_for_jet_finding = list(hadrons_positive) + list(hadrons_negative)
            hadrons_for_jet_finding_charged = list(hadrons_positive_charged) + list(hadrons_negative_charged)

        #print('hadrons for JF size = ',hadrons_for_jet_finding.size())
        # Loop through specified jet R
        for jetR in self.jet_R:

            # Set jet definition and a jet selector
            jet_def = fj.JetDefinition(fj.antikt_algorithm, jetR)
            if jet_collection_label in ['_negative_recombiner']:
                recombiner = fjext.NegativeEnergyRecombiner()
                jet_def.set_recombiner(recombiner)
            jet_selector = fj.SelectorPtMin(self.min_jet_pt) & fj.SelectorAbsRapMax(self.max_jet_y)

            # -- Charged jets - fill jets
            cs_charged = fj.ClusterSequence(hadrons_for_jet_finding_charged, jet_def)
            jets_charged = fj.sorted_by_pt(cs_charged.inclusive_jets())
            jets_selected_charged = jet_selector(jets_charged)
            # -- full jets - fill jets
            cs = fj.ClusterSequence(hadrons_for_jet_finding, jet_def)
            jets = fj.sorted_by_pt(cs.inclusive_jets())
            jets_selected = jet_selector(jets)

            # fill histograms for charged jets
            full_jet = False
            self.fill_jet_histograms(event, jets_selected_charged, jetR, hadrons_positive_charged, hadrons_negative_charged,
                    pid_hadrons_positive_charged, pid_hadrons_negative_charged,
                    jet_collection_label, full_jet) 
            # fill histograms for full jets
            full_jet = True
            self.fill_jet_histograms(event, jets_selected, jetR, hadrons_positive, hadrons_negative,
                    pid_hadrons_positive, pid_hadrons_negative,
                    jet_collection_label, full_jet)
            self.fill_semi_inclusive_chjet_histograms(event, jets_selected, hadrons_for_jet_finding_charged, hadrons_negative_charged,
                    pid_hadrons_positive_charged,
                    jetR, jet_collection_label)


    def fill_jet_histograms(self, event, jets_selected, jetR, hadrons_positive, hadrons_negative,
                        pid_hadrons_positive, pid_hadrons_negative,
                        jet_collection_label, full_jet=True):
    
        ev_weight = event.event_weight
        pt_hat = event.pt_hat
        vertex_x = event.vertex_x
        vertex_y = event.vertex_y
        #print('jet function - pt hat = ',pt_hat)
        jet_type = '_full'
        if full_jet is False:
            jet_type = '_charged'
    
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
                # rotate
    
            jet_px_rot, jet_py_rot, vertex_x_rot, vertex_y_rot, angle_rot = rotate_axes(jet_px, jet_py, vertex_x, vertex_y)
    
            if jet_pt > self.frac_jet_pt_hat * pt_hat: 
                continue
            if abs(vertex_y_rot) < 2:
    
                hname = f'hVertexXPtJetRotate_{jetR}{jet_collection_label}{jet_type}'
                getattr(self, hname).Fill(vertex_x_rot, jet_px_rot, ev_weight) 
    
    
                #print('corr  : jet pt = {:.2f} jet px = {:.2f} jet py = {:.2f} jet pt from xy = {:.2f}'.format(jet_pt, jet_px, jet_py, math.sqrt(jet_px*jet_px + jet_py*jet_py)))
                #print('uncorr: jet pt = {:.2f} jet px = {:.2f} jet py = {:.2f}'.format(jet_pt_uncorrected, jet_px_uncorrected, jet_py_uncorrected))
                #print('not rotated: jet px = {:.2f} jet py = {:.2f} vertex x = {:.2f} vertex y = {:.2f}'.format(jet_px, jet_py, vertex_x, vertex_y))
                #print('rotated:     jet px = {:.2f} jet py = {:.2f} vertex x = {:.2f} vertex y = {:.2f}'.format(jet_px_rot, jet_py_rot, vertex_x_rot, vertex_y_rot))
    
            hname = f'hVertexXPtJetRotateAll_{jetR}{jet_collection_label}{jet_type}'
            getattr(self, hname).Fill(vertex_x_rot, jet_px_rot, ev_weight) 
    
            # fragmentation
            leading_track_pt = 0.
            #if jet.pt() > 10:
                #print("jet pt = ",jet.pt())
            for constituent in jet.constituents():
                hname = f'hFragmentation_{jetR}{jet_collection_label}{jet_type}'
                getattr(self, hname).Fill(jet.pt(), constituent.pt() / jet.pt(), ev_weight) 
                if constituent.pt() > leading_track_pt:
                    leading_track_pt = constituent.pt()
                hname = f'hFragmentationHadron_{jetR}{jet_collection_label}{jet_type}'
                getattr(self, hname).Fill(constituent.pt(), constituent.pt() / jet.pt(), ev_weight) 
                #if constituent.pt() > 10:
                    #print("constituent pt = ", constituent.pt()," jet pt = ", jet.pt(), " constituent status = ", constituent.user_index() )
            hname = f'hFragmentationLeading_{jetR}{jet_collection_label}{jet_type}'
            getattr(self, hname).Fill(jet.pt(), leading_track_pt / jet.pt(), ev_weight) 


    # ---------------------------------------------------------------
    # Fill semi-inclusive charged jet observables modified from analyse_events_STAT
    # ---------------------------------------------------------------
    def fill_semi_inclusive_chjet_histograms(self, event, jets_selected, hadrons_for_jet_finding, hadrons_negative_charged, pid_hadrons_positive_charged, jetR, jet_collection_label=''):

        ev_weight = event.event_weight
        # split events into signal and reference-classed events
        # majority signal to optimise stat. unc.
        frac_signal = 0.8
        is_signal_event = True
        if random.random() > frac_signal:
            is_signal_event = False

        # Jet yield and Delta phi
        #   Hole treatment:
        #    - For shower_recoil case, correct the pt only (and also store unsubtracted pt)
        #    - For negative_recombiner case, no subtraction is needed
        #    - For constituent_subtraction, no subtraction is needed

        pt_IAA = self.semi_inclusive_chjet_observables['IAA']['pt']
        pt_dphi = self.semi_inclusive_chjet_observables['dphi']['pt']

        if self.sqrts == 2760 or self.sqrts == 5020:
            hadron_eta_cut = self.semi_inclusive_chjet_observables['IAA_alice']['hadron_eta_cut']
            hjet_low_trigger_range = self.semi_inclusive_chjet_observables['IAA_alice']['low_trigger_range']
            hjet_high_trigger_range = self.semi_inclusive_chjet_observables['IAA_alice']['high_trigger_range']
            eta_cut_R = self.semi_inclusive_chjet_observables['IAA_alice']['eta_cut_R'] 
            centrality = self.semi_inclusive_chjet_observables['IAA_alice']['centrality']
        elif self.sqrts == 200:
            hadron_eta_cut = self.semi_inclusive_chjet_observables['IAA_star']['hadron_eta_cut']
            hjet_low_trigger_range = self.semi_inclusive_chjet_observables['IAA_star']['low_trigger_range']
            hjet_high_trigger_range = self.semi_inclusive_chjet_observables['IAA_star']['high_trigger_range']
            eta_cut_R = self.semi_inclusive_chjet_observables['IAA_star']['eta_cut_R'] 
            centrality = self.semi_inclusive_chjet_observables['IAA_star']['centrality']

        trigger_array_hjet = []

        for hadron in hadrons_for_jet_finding:

            #pid = pid_hadrons_positive_charged[np.abs(hadron.user_index())-1]
            #charge_pid = charge(pid)
            #print('hadron user index = ', hadron.user_index(), ' charge = ', charge_pid, ' pid = ', pid, ' pt = ', hadron.pt(), ' eta = ', hadron.eta())

            if jet_collection_label in ['_negative_recombiner'] and hadron.user_index() < 0:
                continue

            if abs(hadron.eta()) < hadron_eta_cut:

                # Search for hadron trigger
                if hjet_low_trigger_range[0] < hadron.pt() < hjet_low_trigger_range[1] and not is_signal_event:
                    trigger_array_hjet.append(hadron)
                if hjet_high_trigger_range[0] < hadron.pt() < hjet_high_trigger_range[1] and is_signal_event:
                    trigger_array_hjet.append(hadron)

        if len(trigger_array_hjet) > 0:

            # random selection of the trigger, since we may have more than one found in the event
            trigger = trigger_array_hjet[random.randrange(len(trigger_array_hjet))]

            # Record hadron pt for trigger normalization
            # NOTE: This will record the hadron trigger even if it's not used in the IAA. However,
            #       this is fine because we account for the difference in low and high trigger ranges
            #       when we construct the histograms.
            if jetR == min(self.semi_inclusive_chjet_observables['IAA']['jet_R']):

                hname = f'semi_inclusive_chjet_IAA_pt_alice_trigger_pt'
                getattr(self, hname).Fill(trigger.pt(), ev_weight) 

            # Search for recoil jets
            for jet in jets_selected:
                if abs(jet.eta()) < (eta_cut_R - jetR):

                    if jet_collection_label in ['_shower_recoil']:
                        # Get the corrected jet pt: shower+recoil-holes
                        jet_pt_unsubtracted = jet.pt()
                        jet_pt_holes = 0
                        for temp_hadron in hadrons_negative_charged:
                            if jet.delta_R(temp_hadron) < jetR:
                                jet_pt_holes += temp_hadron.pt()
                        jet_pt = jet_pt_unsubtracted - jet_pt_holes
                    else:
                        jet_pt = jet_pt_unsubtracted = jet.pt()

                    if self.centrality_accepted(centrality):
                        if is_signal_event:
                            if jetR in self.semi_inclusive_chjet_observables['IAA']['jet_R']:
                                if np.abs(jet.delta_phi_to(trigger)) > (np.pi - 0.6):
                                    if pt_IAA[0] < jet_pt < pt_IAA[1]:

                                        hname = f'semi_inclusive_chjet_IAA_pt_alice_R{jetR}_highTrigger{jet_collection_label}'
                                        getattr(self, hname).Fill(jet_pt, ev_weight) 
                                        if jet_collection_label in ['_shower_recoil']:
                                            hname = f'semi_inclusive_chjet_IAA_pt_alice_R{jetR}_highTrigger{jet_collection_label}_unsubtracted'
                                            getattr(self, hname).Fill(jet_pt_unsubtracted, ev_weight) 
                                            #self.observable_dict_event[f'semi_inclusive_chjet_IAA_pt_alice_R{jetR}_highTrigger{jet_collection_label}_unsubtracted'].append(jet_pt_unsubtracted)

                            if jetR in self.semi_inclusive_chjet_observables['dphi']['jet_R']:
                                if pt_dphi[0] < jet_pt < pt_dphi[-1]:

                                    hname = f'semi_inclusive_chjet_dphi_alice_R{jetR}_highTrigger{jet_collection_label}'
                                    getattr(self, hname).Fill(jet_pt, trigger.delta_phi_to(jet), ev_weight) 

                        else:

                            if jetR in self.semi_inclusive_chjet_observables['IAA']['jet_R']:
                                if np.abs(jet.delta_phi_to(trigger)) > (np.pi - 0.6):
                                    if pt_IAA[0] < jet_pt < pt_IAA[1]:

                                        hname = f'semi_inclusive_chjet_IAA_pt_alice_R{jetR}_lowTrigger{jet_collection_label}'
                                        getattr(self, hname).Fill(jet_pt, ev_weight) 
                                        if jet_collection_label in ['_shower_recoil']:
                                            hname = f'semi_inclusive_chjet_IAA_pt_alice_R{jetR}_lowTrigger{jet_collection_label}_unsubtracted'
                                            getattr(self, hname).Fill(jet_pt_unsubtracted, ev_weight) 
                                            #self.observable_dict_event[f'semi_inclusive_chjet_IAA_pt_alice_R{jetR}_highTrigger{jet_collection_label}_unsubtracted'].append(jet_pt_unsubtracted)

                            if jetR in self.semi_inclusive_chjet_observables['dphi']['jet_R']:
                                if pt_dphi[0] < jet_pt < pt_dphi[-1]:

                                    hname = f'semi_inclusive_chjet_dphi_alice_R{jetR}_lowTrigger{jet_collection_label}'
                                    getattr(self, hname).Fill(jet_pt, trigger.delta_phi_to(jet), ev_weight) 


def rotate_axes(px, py, vertex_x, vertex_y):

    # rotate axes such that particle travelling parallel to x axis
    #if px > 0:
    px_rot = math.sqrt(px*px + py*py)
    #else:

    py_rot = 0.
    if px > 0:
        angle_rot = math.atan(py/px)
    else:
        angle_rot = math.atan(py/px) + np.pi
    vertex_x_rot = vertex_x * math.cos(angle_rot) + vertex_y * math.sin(angle_rot)
    vertex_y_rot = -vertex_x * math.sin(angle_rot) + vertex_y * math.cos(angle_rot)

    return px_rot, py_rot, vertex_x_rot, vertex_y_rot, angle_rot





def dotproduct(v1, v2):
      return sum((a*b) for a, b in zip(v1, v2))

def length(v):
      return math.sqrt(dotproduct(v, v))

def angle(v1, v2):
      return math.acos(dotproduct(v1, v2) / ((length(v1) * length(v2))+0.00000001))

def py_ang(v1, v2):
        """ Returns the angle in radians between vectors 'v1' and 'v2'    """
        cosang = np.dot(v1, v2)
        sinang = np.linalg.norm(np.cross(v1, v2))
        return np.arctan2(sinang, cosang)

def unit_vector(vector):
    """ Returns the unit vector of the vector.  """
    return vector / np.linalg.norm(vector)

def angle_between(v1, v2):
    """ Returns the angle between two vectors.  """
    v1_u = unit_vector(v1)
    v2_u = unit_vector(v2)
    return np.arccos(np.clip(np.dot(v1_u, v2_u), -1.0, 1.0))

    # ---------------------------------------------------------------
    # Compute electric charge from pid
    # ---------------------------------------------------------------
def charge(pid):

    if pid in [11, 13, -211, -321, -2212, -3222, 3112, 3312, 3334]:
        return -1.
    elif pid in [-11, -13, 211, 321, 2212, 3222, -3112, -3312, -3334]:
        return 1.
    elif pid in [22, 111, 2112]:
        return 0.
    else:
        sys.exit(f'failed to compute charge of pid {pid}')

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
