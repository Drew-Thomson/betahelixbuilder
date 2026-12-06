/*******************************************************************************************************************************
This file is a part of the protein side-chain packing software FASPR

Copyright (c) 2020 Xiaoqiang Huang (tommyhuangthu@foxmail.com, xiaoqiah@umich.edu)

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation 
files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, 
modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the 
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES 
OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE 
LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR 
IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
********************************************************************************************************************************/
#pragma warning(disable:4305)
#include "RotamerBuilder.h"
#include <array>
#include <cmath>
#include <stdio.h>
#include <cctype>

extern string PROGRAM_PATH;
extern string ROTLIB2010;

#define WGT_CYS  5.5
#define WGT_ASP  2.0
#define WGT_GLU  1.0
#define WGT_PHE  1.5
#define WGT_HIS  3.0
#define WGT_ILE  1.0
#define WGT_LYS  2.0
#define WGT_LEU  2.0
#define WGT_MET  1.5
#define WGT_ASN  2.0
#define WGT_PRO  1.5
#define WGT_GLN  2.5
#define WGT_ARG  1.5
#define WGT_SER  1.5
#define WGT_THR  2.0
#define WGT_VAL  2.0
#define WGT_TRP  3.5
#define WGT_TYR  1.5
#define WGT_DCY  5.5
#define WGT_DAS  2.0
#define WGT_DGL  1.0
#define WGT_DPN  1.5
#define WGT_DHI  3.0
#define WGT_DIL  1.0
#define WGT_DLY  2.0
#define WGT_DLE  2.0
#define WGT_MED  1.5
#define WGT_DSG  2.0
#define WGT_DPR  1.5
#define WGT_DGN  2.5
#define WGT_DAR  1.5
#define WGT_DSN  1.5
#define WGT_DTH  2.0
#define WGT_DVA  2.0
#define WGT_DTR  3.5
#define WGT_DTY  1.5
#define ROT_PROB_CUT_MIN  0.01
#define ROT_PROB_CUT_ACC  0.97

void RotamerBuilder::LoadSeq()
{
  Pdb2Fas();
  subStat.assign(nres,1);
  PhiPsi();
}

void RotamerBuilder::LoadSeqFromString(const string &target_seq)
{
  Pdb2Fas();
  subStat.assign(nres,1);
  string stmp=seq;
  seq.clear();
  for(size_t i=0;i<target_seq.size();i++){
    char aa=target_seq[i];
    if(isalpha((unsigned char)aa)){
      seq.push_back(aa);
    }
  }
  if(seq.size()!=(size_t)nres){
    throw std::runtime_error("sequence length does not match structure residue count");
  }
  for(int i=0;i<nres;i++){
    if(stmp[i]!=seq[i])One2Three(seq[i],pdb[i].name);
  }
  PhiPsi();
}

void RotamerBuilder::LoadSeq(string &seqfile)
{
  LoadSeq();
  string stmp=seq;
  string buf,tmp;
  ifstream infile;
  infile.open(seqfile.c_str());
  if(!infile){
#ifdef DASPR_LIBRARY_MODE
    throw std::runtime_error("cannot open sequence file: " + seqfile);
#else
    cerr<<"error! cannot open sequence file: "<<seqfile<<endl;
    exit(0);
#endif
  }
  while(!infile.eof()){
    buf.clear();
    getline(infile,buf);
    if(buf.empty())break;
    if(buf[0]=='>')continue;
    tmp.append(buf);
  }
  infile.close();
  
  seq.clear();
  int i;
  char aa;
  for(i=0;i<tmp.size();i++){
    aa = tmp[i];
    if(isalpha((unsigned char)aa)){
      seq.push_back(aa);
    }
  }
  if(seq.size()!=nres){
#ifdef DASPR_LIBRARY_MODE
    throw std::runtime_error("sequence length from file differs from structure");
#else
    cout<<"error! the sequence length from file is different from the sequence length from structure"<<endl;
    exit(0);
#endif
  }
  //probably need to remove this bit? converts lower to upper and we don't want that here
  for(i=0;i<nres;i++){
    // if(seq[i]>='a'){
    //   seq[i]-=32;
    //   if(stmp[i]==seq[i]) subStat[i]=0;
    // }
    if(stmp[i]!=seq[i])One2Three(seq[i],pdb[i].name);
  }
  PhiPsi();
}
void RotamerBuilder::LoadParameter()
{
  wRotlib['C']=WGT_CYS;
  wRotlib['D']=WGT_ASP;
  wRotlib['E']=WGT_GLU;
  wRotlib['F']=WGT_PHE;
  wRotlib['H']=WGT_HIS;
  wRotlib['I']=WGT_ILE;
  wRotlib['K']=WGT_LYS;
  wRotlib['L']=WGT_LEU;
  wRotlib['M']=WGT_MET;
  wRotlib['N']=WGT_ASN;
  wRotlib['P']=WGT_PRO;
  wRotlib['Q']=WGT_GLN;
  wRotlib['R']=WGT_ARG;
  wRotlib['S']=WGT_SER;
  wRotlib['T']=WGT_THR;
  wRotlib['V']=WGT_VAL;
  wRotlib['W']=WGT_TRP;
  wRotlib['Y']=WGT_TYR;
  wRotlib['c']=WGT_DCY;
  wRotlib['d']=WGT_DAS;
  wRotlib['e']=WGT_DGL;
  wRotlib['f']=WGT_DPN;
  wRotlib['h']=WGT_DHI;
  wRotlib['i']=WGT_DIL;
  wRotlib['k']=WGT_DLY;
  wRotlib['l']=WGT_DLE;
  wRotlib['m']=WGT_MED;
  wRotlib['n']=WGT_DAS;
  wRotlib['p']=WGT_DPR;
  wRotlib['q']=WGT_DGN;
  wRotlib['r']=WGT_DAR;
  wRotlib['s']=WGT_DSN;
  wRotlib['t']=WGT_DTH;
  wRotlib['v']=WGT_DVA;
  wRotlib['w']=WGT_DTR;
  wRotlib['y']=WGT_DTY;
}

void RotamerBuilder::LoadBBdepRotlib2010()
{
  map<char,int> Chin;//number of chi for the residue
  map<char,int> Rotn;//rotamer number of a residue
  map<char,int> Rotl;//skipped line in reading rotamer library
  Chin['R']=4;Chin['N']=2;Chin['D']=2;Chin['C']=1;Chin['Q']=3;Chin['E']=3;Chin['H']=2;Chin['I']=2;
  Chin['L']=2;Chin['K']=4;Chin['M']=3;Chin['F']=2;Chin['P']=2;Chin['S']=1;Chin['T']=1;Chin['W']=2;
  Chin['Y']=2;Chin['V']=1;
  Chin['r']=4;Chin['n']=2;Chin['d']=2;Chin['c']=1;Chin['q']=3;Chin['e']=3;Chin['h']=2;Chin['i']=2;
  Chin['l']=2;Chin['k']=4;Chin['m']=3;Chin['f']=2;Chin['p']=2;Chin['s']=1;Chin['t']=1;Chin['w']=2;
  Chin['y']=2;Chin['v']=1;

  Rotn['R']=75;Rotn['N']=36;Rotn['D']=18;Rotn['C']=3;Rotn['Q']=108;Rotn['E']=54;Rotn['H']=36;
  Rotn['I']=9;Rotn['L']=9;Rotn['K']=73;Rotn['M']=27;Rotn['F']=18;Rotn['P']=2;Rotn['S']=3;
  Rotn['T']=3;Rotn['W']=36;Rotn['Y']=18;Rotn['V']=3;
  Rotn['r']=75;Rotn['n']=36;Rotn['d']=18;Rotn['c']=3;Rotn['q']=108;Rotn['e']=54;Rotn['h']=36;
  Rotn['i']=9;Rotn['l']=9;Rotn['k']=73;Rotn['m']=27;Rotn['f']=18;Rotn['p']=2;Rotn['s']=3;
  Rotn['t']=3;Rotn['w']=36;Rotn['y']=18;Rotn['v']=3;

  //need to increment these in same manner for d amino acids to follow in same order
  Rotl['R']=0;Rotl['N']=75;Rotl['D']=111;Rotl['C']=129;Rotl['Q']=132;Rotl['E']=240;Rotl['H']=294;
  Rotl['I']=330;Rotl['L']=339;Rotl['K']=348;Rotl['M']=421;Rotl['F']=448;Rotl['P']=466;Rotl['S']=468;
  Rotl['T']=471;Rotl['W']=474;Rotl['Y']=510;Rotl['V']=528;
  Rotl['r']=531;Rotl['n']=606;Rotl['d']=642;Rotl['c']=660;Rotl['q']=663;Rotl['e']=771;Rotl['h']=825;
  Rotl['i']=861;Rotl['l']=870;Rotl['k']=879;Rotl['m']=952;Rotl['f']=979;Rotl['p']=997;Rotl['s']=999;
  Rotl['t']=1002;Rotl['w']=1005;Rotl['y']=1041;Rotl['v']=1059;

  int i,j,k;
  int phin,psin,Xn;
  float p,mp,ap;
  string buf;
  FV1 ftmp,stmp;
  FV2 ctmp;
  fstream infile;
  short sht;
  string rotfile=ROTLIB2010;

  infile.open(rotfile.c_str(),ios::in|ios::binary);
  if(!infile){
#ifdef DASPR_LIBRARY_MODE
    throw std::runtime_error("cannot open rotamer library: " + rotfile);
#else
    cerr<<"error! cannot open rotamer library "<<rotfile<<endl;
    exit(0);
#endif
  }
  for(i=0;i<nres;i++){
    mp=0.;
    if(subStat[i]==0||seq[i]=='A'||seq[i]=='G'||seq[i]=='a'){
      goto CT;
    }

    p=phi[i]+180.;
    phin=(int)floor((p+5.)/10.);
    if(phin>=36){
      phin-=36;
    }
    p=psi[i]+180.;
    psin=(int)floor((p+5.)/10.);
    if(psin>=36){
      psin-=36;
    }
    Xn=Chin[seq[i]];
    infile.seekg((1296*Rotl[seq[i]]+(36*phin+psin)*Rotn[seq[i]])*20,ios::beg);
    ap=0.;
    for(j=0;j<Rotn[seq[i]];j++){
      infile.read((char*)&p,4);
      if(p<ROT_PROB_CUT_MIN)break;
      if(p==0.){
        p=1e-7;
      }
      if(p>mp){
        mp=p;
      }
      stmp.push_back(p);
      for(k=0;k<Xn;k++){
        infile.read((char*)&sht,2);
        ftmp.push_back(((float)sht)/10.);
      }
      infile.seekg((8-Xn)*2,ios::cur);//skip the other fields
      ctmp.push_back(ftmp);
      ftmp.clear();
      ap+=p;
      if(ap>ROT_PROB_CUT_ACC)break;
    }
CT:    chi.push_back(ctmp);
    ctmp.clear();
    nrots.push_back(stmp.size());
    probRot.push_back(stmp);
    stmp.clear();
    maxProb.push_back(mp);
  }
  infile.close();
  Rotn.clear();
  Rotl.clear();
  Chin.clear();
}


void RotamerBuilder::RotlibFromBinary2Text(string binlibfile,string &txtlibfile)
{
  fstream infile;
  string pp=PROGRAM_PATH+binlibfile;
  infile.open(pp.c_str(),ios::in|ios::binary);
  if(!infile){
    cerr<<"error! cannot open rotamer library "<<pp<<endl;exit(0);
  }
  ofstream outfile;
  outfile.open(txtlibfile.c_str());
  outfile<<setiosflags(ios::fixed)<<setprecision(6);
  while(!infile.eof()){
    float p;
    infile.read((char*)&p,4);
    outfile<<setprecision(6)<<setw(8)<<p;
    short val;
    for(int i=0;i<8;++i){
      infile.read((char*)&val,2);
      outfile<<setprecision(1)<<setw(7)<<(float)val/10.0;
    }
    outfile<<endl;
  }
  infile.close();
  outfile.close();
}

/**************************************************************
RotlibFromText2Binary() converts an standard Dunbrack library
into a binary rotamer library for fast access
***************************************************************/
void RotamerBuilder::RotlibFromText2Binary(string &fulltextlib,string &binlibfile)
{
  ofstream outfile;
  outfile.open(binlibfile.c_str(),ios::binary);

  char inpath[2048];
  sprintf(inpath,"%s%s",PROGRAM_PATH.c_str(),fulltextlib.c_str());
  FILE* infile=fopen(inpath,"r");
  if(infile==NULL){
    cerr<<"error! cannot open rotamer library "<<inpath<<endl;
    exit(0);
  }
  char line[2048];
  while(fgets(line,2048,infile)){
    if(line[0]=='#') continue;
    char aaname[4];
    int phi,psi;
    int a,b,c,d,e;
    float prob,x1,x2,x3,x4,v1,v2,v3,v4;
    sscanf(line,"%s %d %d %d %d %d %d %d %f %f %f %f %f %f %f %f %f\n",
      aaname,&phi,&psi,&a,&b,&c,&d,&e,&prob,&x1,&x2,&x3,&x4,&v1,&v2,&v3,&v4);
    if(phi==180 || psi==180) continue;
    outfile.write((char*)&prob,sizeof(float));
    short s1=(short)(10*x1);
    short s2=(short)(10*x2);
    short s3=(short)(10*x3);
    short s4=(short)(10*x4);
    short s5=(short)(10*v1);
    short s6=(short)(10*v2);
    short s7=(short)(10*v3);
    short s8=(short)(10*v4);
    outfile.write((char*)&s1,sizeof(short));
    outfile.write((char*)&s2,sizeof(short));
    outfile.write((char*)&s3,sizeof(short));
    outfile.write((char*)&s4,sizeof(short));
    outfile.write((char*)&s5,sizeof(short));
    outfile.write((char*)&s6,sizeof(short));
    outfile.write((char*)&s7,sizeof(short));
    outfile.write((char*)&s8,sizeof(short));
  }
  fclose(infile);
  outfile.close();
}

int RotamerBuilder::LoadBackbone(int site)
{
  if(subStat[site]==0)stru[site]=pdb[site]; //maybe comment this out?
  else if(seq[site]=='G')return 0;
  else{
    int i;
    SV1 atmp=sidechainTopo[seq[site]].atnames;
    for(i=0;i<atmp.size();i++){
      stru[site].atNames.push_back(atmp[i]);
      stru[site].atTypes.push_back(atmp[i][1]);
    }
    FV1 p,xyz;
    p=sidechainTopo[seq[site]].ic[0];
    Internal2Cartesian(stru[site].xyz[2],stru[site].xyz[0],stru[site].xyz[1],p,xyz);
    stru[site].xyz.push_back(xyz);
  }
  return 0;
}

void RotamerBuilder::SideChain(int site,int rot,FV2& rxyz)
{
  rxyz.clear();
  FV2 ftmp2=stru[site].xyz;
  int i,chipos=0;
  IV1 Inx;
  FV1 p,xyz,dihe=chi[site][rot];
  //starting from i=1 to skip the CB atoms
  for(i=1;i<sidechainTopo[seq[site]].atnames.size();i++){
    Inx=sidechainTopo[seq[site]].former3AtomIdx[i];
    p=sidechainTopo[seq[site]].ic[i];
    if(p[2]==181.0){
      p[2]=dihe[chipos];chipos++;
    }
    Internal2Cartesian(ftmp2[Inx[0]],ftmp2[Inx[1]],ftmp2[Inx[2]],p,xyz);
    ftmp2.push_back(xyz);
    rxyz.push_back(xyz);
    xyz.clear();
  }
}

void RotamerBuilder::PhiPsi()
{
  stru.clear();
  static const std::array<int, 256> kAtNum = []() {
    std::array<int, 256> n{};
    n[(unsigned char)'C']=n[(unsigned char)'S']=6;
    n[(unsigned char)'P']=n[(unsigned char)'T']=n[(unsigned char)'V']=7;
    n[(unsigned char)'M']=n[(unsigned char)'N']=n[(unsigned char)'D']=n[(unsigned char)'I']=n[(unsigned char)'L']=8;
    n[(unsigned char)'Q']=n[(unsigned char)'E']=n[(unsigned char)'K']=9;
    n[(unsigned char)'H']=10;n[(unsigned char)'R']=n[(unsigned char)'F']=11;
    n[(unsigned char)'Y']=12;n[(unsigned char)'W']=14;n[(unsigned char)'A']=5;
    n[(unsigned char)'c']=n[(unsigned char)'s']=6;
    n[(unsigned char)'p']=n[(unsigned char)'t']=n[(unsigned char)'v']=7;
    n[(unsigned char)'m']=n[(unsigned char)'n']=n[(unsigned char)'d']=n[(unsigned char)'i']=n[(unsigned char)'l']=8;
    n[(unsigned char)'q']=n[(unsigned char)'e']=n[(unsigned char)'k']=9;
    n[(unsigned char)'h']=10;n[(unsigned char)'r']=n[(unsigned char)'f']=11;
    n[(unsigned char)'y']=12;n[(unsigned char)'w']=14;n[(unsigned char)'a']=5;
    return n;
  }();
  int i,j,k,l,Inx[4];
  SV1 stmp(4," N  ");stmp[1]=" CA ";stmp[2]=" C  ";stmp[3]=" O  ";
  //default, set phi as -60 and psi as 60 (see SCWRL4 paper)
  phi.assign(nres,-60.);
  psi.assign(nres,60.);
  Residue rtmp;
  for(i=0;i<nres;i++){
    if(pdb[i].atNames.size()<3){
#ifdef DASPR_LIBRARY_MODE
      throw std::runtime_error("incomplete backbone at residue");
#else
      cout<<"error! backbone is incomplete at residue: "<<pdb[i].name<<pdb[i].pos<<", please check!"<<endl;
      exit(0);
#endif
    }
    l=0;
    for(j=0;j<pdb[i].atNames.size();j++){
      for(k=0;k<4;k++){
        if(pdb[i].atNames[j]==stmp[k]){
          Inx[k]=j;
          l++;
        }
      }
      if(l==4)break;
    }
    if(l<4){
      if(l==3){
        l=0;
        for(j=0;j<pdb[i].atNames.size();j++){
          for(k=0;k<3;k++){
            if(pdb[i].atNames[j]==stmp[k]){
              Inx[k]=j;l++;
            }
          }
          if(l==3) goto ADDO;
        }
      }
#ifdef DASPR_LIBRARY_MODE
      throw std::runtime_error("incomplete backbone (<4 atoms) at residue");
#else
      cout<<"error: backbone is incomplete at residue: "<<pdb[i].name<<pdb[i].pos<<", please check!"<<endl;
      exit(0);
#endif
ADDO:      Inx[3]=pdb[i].atNames.size();
      FV1 p(3,1.234),xyz;p[1]=120;p[2]=180;
      if(i==nres-1){
        Internal2Cartesian(pdb[i].xyz[Inx[0]],pdb[i].xyz[Inx[1]],pdb[i].xyz[Inx[2]],p,xyz);
      }
      else if(Distance(pdb[i].xyz[2],pdb[i+1].xyz[0])>BONDDIST){
        Internal2Cartesian(pdb[i].xyz[Inx[0]],pdb[i].xyz[Inx[1]],pdb[i].xyz[Inx[2]],p,xyz);
      }
      else{
        Internal2Cartesian(pdb[i+1].xyz[0],pdb[i].xyz[Inx[1]],pdb[i].xyz[Inx[2]],p,xyz);
      }
      pdb[i].xyz.push_back(xyz);
    }
    rtmp.chID=pdb[i].chID;rtmp.ins=pdb[i].ins;rtmp.name=pdb[i].name;rtmp.pos=pdb[i].pos;
    rtmp.atNames=stmp;rtmp.atTypes="NCCO";
    for(j=0;j<4;j++){
      rtmp.xyz.push_back(pdb[i].xyz[Inx[j]]);
    }
    stru.push_back(rtmp);
    rtmp.atNames.clear();
    rtmp.atTypes.clear();
    rtmp.xyz.clear();
    if(subStat[i]==0){
      if(kAtNum[(unsigned char)seq[i]]>pdb[i].atNames.size()){
#ifndef DASPR_QUIET
        cout<<"warning! incomplete residue "<<pdb[i].name<<pdb[i].pos<<endl;
#endif
        subStat[i]=1;
      }
    }
    for(j=0;j<3;j++){
      if(Distance(stru[i].xyz[j],stru[i].xyz[j+1])>BONDDIST){
#ifndef DASPR_QUIET
        cout<<"warning! chain is discontinuous at residue "<<pdb[i].name<<stru[i].pos<<endl;
#endif
      }
    }
    if(i==0)continue;
    if(Distance(stru[i-1].xyz[2],stru[i].xyz[0])>BONDDIST){
#ifndef DASPR_QUIET
      cout<<"warning! chain is discontinuous at ";
      cout<<seq[i-1]<<stru[i-1].pos<<" and "<<seq[i]<<stru[i].pos<<endl;
#endif
      continue;
    }
    psi[i-1]=Dihedral(stru[i-1].xyz[0],stru[i-1].xyz[1],stru[i-1].xyz[2],stru[i].xyz[0]);
    phi[i]=Dihedral(stru[i-1].xyz[2],stru[i].xyz[0],stru[i].xyz[1],stru[i].xyz[2]);
  }
}

void RotamerBuilder::AssignSidechainTopology()
{
  Topology ttmp;
  IV1 itmp;
  FV1 ftmp;

  //Ala
  ttmp.nchi=0;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(-122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['A']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Arg
  ttmp.nchi=4;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(-122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.52);ftmp.push_back(114.1);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD ");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.52);ftmp.push_back(111.5);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" NE ");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);itmp.push_back(7);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.461);ftmp.push_back(112);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CZ ");
  itmp.push_back(5);itmp.push_back(6);itmp.push_back(7);itmp.push_back(8);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.33);ftmp.push_back(124.5);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" NH1");
  itmp.push_back(6);itmp.push_back(7);itmp.push_back(8);itmp.push_back(9);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.326);ftmp.push_back(120);ftmp.push_back(0);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" NH2");
  itmp.push_back(9);itmp.push_back(7);itmp.push_back(8);itmp.push_back(10);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.326);ftmp.push_back(120);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['R']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Asn
  ttmp.nchi=2;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(-122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.516);ftmp.push_back(112.7);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" OD1");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.231);ftmp.push_back(120.8);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" ND2");
  itmp.push_back(6);itmp.push_back(4);itmp.push_back(5);itmp.push_back(7);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.328);ftmp.push_back(116.5);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['N']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Asp
  ttmp.nchi=2;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(-122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.516);ftmp.push_back(112.7);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" OD1");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.25);ftmp.push_back(118.5);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" OD2");
  itmp.push_back(6);itmp.push_back(4);itmp.push_back(5);itmp.push_back(7);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.25);ftmp.push_back(118.5);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['D']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Cys
  ttmp.nchi=1;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(-122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" SG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.807);ftmp.push_back(114);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['C']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Gln
  ttmp.nchi=3;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(-122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.52);ftmp.push_back(114.1);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD ");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.516);ftmp.push_back(112.7);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" OE1");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);itmp.push_back(7);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.231);ftmp.push_back(120.8);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" NE2");
  itmp.push_back(7);itmp.push_back(5);itmp.push_back(6);itmp.push_back(8);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.328);ftmp.push_back(116.5);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['Q']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Glu
  ttmp.nchi=3;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(-122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.52);ftmp.push_back(114.1);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD ");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.516);ftmp.push_back(112.7);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" OE1");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);itmp.push_back(7);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.25);ftmp.push_back(118.5);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" OE2");
  itmp.push_back(7);itmp.push_back(5);itmp.push_back(6);itmp.push_back(8);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.25);ftmp.push_back(118.5);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['E']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //His
  ttmp.nchi=2;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(-122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.5);ftmp.push_back(113.8);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" ND1");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.378);ftmp.push_back(122.7);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD2");
  itmp.push_back(6);itmp.push_back(4);itmp.push_back(5);itmp.push_back(7);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.354);ftmp.push_back(131);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CE1");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);itmp.push_back(8);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.32);ftmp.push_back(109.2);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" NE2");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(7);itmp.push_back(9);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.374);ftmp.push_back(107.2);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['H']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Ile
  ttmp.nchi=2;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.546);ftmp.push_back(111.5);ftmp.push_back(-122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG1");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.3);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG2");
  itmp.push_back(5);itmp.push_back(1);itmp.push_back(4);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.521);ftmp.push_back(110.5);ftmp.push_back(-122.6);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD1");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(7);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.516);ftmp.push_back(114);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['I']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Leu
  ttmp.nchi=2;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(-122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(116.3);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD1");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.521);ftmp.push_back(110.5);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD2");
  itmp.push_back(6);itmp.push_back(4);itmp.push_back(5);itmp.push_back(7);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.521);ftmp.push_back(110.5);ftmp.push_back(122.6);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['L']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Lys
  ttmp.nchi=4;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(-122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.52);ftmp.push_back(114.1);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD ");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.52);ftmp.push_back(111.5);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CE ");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);itmp.push_back(7);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.52);ftmp.push_back(111.5);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" NZ ");
  itmp.push_back(5);itmp.push_back(6);itmp.push_back(7);itmp.push_back(8);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.489);ftmp.push_back(112);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['K']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Met
  ttmp.nchi=3;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(-122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.52);ftmp.push_back(114.1);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" SD ");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.807);ftmp.push_back(112.7);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CE ");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);itmp.push_back(7);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.789);ftmp.push_back(100.8);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['M']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Phe
  ttmp.nchi=2;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(-122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.5);ftmp.push_back(113.8);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD1");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.391);ftmp.push_back(120.7);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD2");
  itmp.push_back(6);itmp.push_back(4);itmp.push_back(5);itmp.push_back(7);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.391);ftmp.push_back(120.7);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CE1");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);itmp.push_back(8);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.393);ftmp.push_back(120.7);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CE2");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(7);itmp.push_back(9);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.393);ftmp.push_back(120.7);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CZ ");
  itmp.push_back(5);itmp.push_back(6);itmp.push_back(8);itmp.push_back(10);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.39);ftmp.push_back(120);ftmp.push_back(0);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['F']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Pro
  ttmp.nchi=2;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(103.2);ftmp.push_back(-120);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.495);ftmp.push_back(104.5);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD ");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.507);ftmp.push_back(105.5);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['P']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Ser
  ttmp.nchi=1;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(-122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" OG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.417);ftmp.push_back(110.8);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['S']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Thr
  ttmp.nchi=1;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.542);ftmp.push_back(111.5);ftmp.push_back(-122);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" OG1");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.433);ftmp.push_back(109.5);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG2");
  itmp.push_back(5);itmp.push_back(1);itmp.push_back(4);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.521);ftmp.push_back(110.5);ftmp.push_back(-120);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['T']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Trp
  ttmp.nchi=2;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(-122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.5);ftmp.push_back(113.8);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD1");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.365);ftmp.push_back(126.9);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD2");
  itmp.push_back(6);itmp.push_back(4);itmp.push_back(5);itmp.push_back(7);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.433);ftmp.push_back(126.7);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" NE1");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);itmp.push_back(8);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.375);ftmp.push_back(110.2);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CE2");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(7);itmp.push_back(9);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.413);ftmp.push_back(107.2);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CE3");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(7);itmp.push_back(10);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.4);ftmp.push_back(133.9);ftmp.push_back(0);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CZ2");
  itmp.push_back(5);itmp.push_back(7);itmp.push_back(9);itmp.push_back(11);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.399);ftmp.push_back(122.4);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CZ3");
  itmp.push_back(5);itmp.push_back(7);itmp.push_back(10);itmp.push_back(12);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.392);ftmp.push_back(118.7);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CH2");
  itmp.push_back(7);itmp.push_back(9);itmp.push_back(11);itmp.push_back(13);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.372);ftmp.push_back(117.5);ftmp.push_back(0);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['W']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Tyr
  ttmp.nchi=2;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(-122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.511);ftmp.push_back(113.8);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD1");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.394);ftmp.push_back(120.8);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD2");
  itmp.push_back(6);itmp.push_back(4);itmp.push_back(5);itmp.push_back(7);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.394);ftmp.push_back(120.8);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CE1");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);itmp.push_back(8);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.392);ftmp.push_back(121.1);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CE2");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(7);itmp.push_back(9);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.392);ftmp.push_back(121.1);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CZ ");
  itmp.push_back(5);itmp.push_back(6);itmp.push_back(8);itmp.push_back(10);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.385);ftmp.push_back(119.5);ftmp.push_back(0);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" OH ");
  itmp.push_back(6);itmp.push_back(8);itmp.push_back(10);itmp.push_back(11);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.376);ftmp.push_back(119.7);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['Y']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Val
  ttmp.nchi=1;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.546);ftmp.push_back(111.5);ftmp.push_back(-122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG1");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.521);ftmp.push_back(110.5);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG2");
  itmp.push_back(5);itmp.push_back(1);itmp.push_back(4);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.521);ftmp.push_back(110.5);ftmp.push_back(122.6);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['V']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Dal   JUST CHANGING CB DIHEDRALS and CG for T and I just now
  ttmp.nchi=0;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['a']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Dar
  ttmp.nchi=4;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.52);ftmp.push_back(114.1);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD ");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.52);ftmp.push_back(111.5);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" NE ");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);itmp.push_back(7);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.461);ftmp.push_back(112);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CZ ");
  itmp.push_back(5);itmp.push_back(6);itmp.push_back(7);itmp.push_back(8);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.33);ftmp.push_back(124.5);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" NH1");
  itmp.push_back(6);itmp.push_back(7);itmp.push_back(8);itmp.push_back(9);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.326);ftmp.push_back(120);ftmp.push_back(0);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" NH2");
  itmp.push_back(9);itmp.push_back(7);itmp.push_back(8);itmp.push_back(10);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.326);ftmp.push_back(120);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['r']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Dsg
  ttmp.nchi=2;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.516);ftmp.push_back(112.7);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" OD1");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.231);ftmp.push_back(120.8);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" ND2");
  itmp.push_back(6);itmp.push_back(4);itmp.push_back(5);itmp.push_back(7);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.328);ftmp.push_back(116.5);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['n']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Das
  ttmp.nchi=2;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.516);ftmp.push_back(112.7);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" OD1");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.25);ftmp.push_back(118.5);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" OD2");
  itmp.push_back(6);itmp.push_back(4);itmp.push_back(5);itmp.push_back(7);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.25);ftmp.push_back(118.5);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['d']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Dcy
  ttmp.nchi=1;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" SG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.807);ftmp.push_back(114);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['c']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Dgn
  ttmp.nchi=3;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.52);ftmp.push_back(114.1);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD ");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.516);ftmp.push_back(112.7);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" OE1");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);itmp.push_back(7);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.231);ftmp.push_back(120.8);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" NE2");
  itmp.push_back(7);itmp.push_back(5);itmp.push_back(6);itmp.push_back(8);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.328);ftmp.push_back(116.5);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['q']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Dgl
  ttmp.nchi=3;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.52);ftmp.push_back(114.1);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD ");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.516);ftmp.push_back(112.7);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" OE1");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);itmp.push_back(7);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.25);ftmp.push_back(118.5);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" OE2");
  itmp.push_back(7);itmp.push_back(5);itmp.push_back(6);itmp.push_back(8);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.25);ftmp.push_back(118.5);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['e']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Dhi
  ttmp.nchi=2;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.5);ftmp.push_back(113.8);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" ND1");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.378);ftmp.push_back(122.7);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD2");
  itmp.push_back(6);itmp.push_back(4);itmp.push_back(5);itmp.push_back(7);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.354);ftmp.push_back(131);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CE1");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);itmp.push_back(8);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.32);ftmp.push_back(109.2);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" NE2");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(7);itmp.push_back(9);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.374);ftmp.push_back(107.2);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['h']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Dil flipped CB and CG2 dihedrals
  ttmp.nchi=2;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.546);ftmp.push_back(111.5);ftmp.push_back(122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG1");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.3);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG2");
  itmp.push_back(5);itmp.push_back(1);itmp.push_back(4);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.521);ftmp.push_back(110.5);ftmp.push_back(122.6);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD1");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(7);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.516);ftmp.push_back(114);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['i']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Dle
  ttmp.nchi=2;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(116.3);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD1");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.521);ftmp.push_back(110.5);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD2");
  itmp.push_back(6);itmp.push_back(4);itmp.push_back(5);itmp.push_back(7);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.521);ftmp.push_back(110.5);ftmp.push_back(122.6);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['l']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Dly
  ttmp.nchi=4;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.52);ftmp.push_back(114.1);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD ");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.52);ftmp.push_back(111.5);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CE ");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);itmp.push_back(7);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.52);ftmp.push_back(111.5);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" NZ ");
  itmp.push_back(5);itmp.push_back(6);itmp.push_back(7);itmp.push_back(8);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.489);ftmp.push_back(112);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['k']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Med
  ttmp.nchi=3;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.52);ftmp.push_back(114.1);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" SD ");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.807);ftmp.push_back(112.7);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CE ");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);itmp.push_back(7);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.789);ftmp.push_back(100.8);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['m']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Dpn
  ttmp.nchi=2;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.5);ftmp.push_back(113.8);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD1");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.391);ftmp.push_back(120.7);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD2");
  itmp.push_back(6);itmp.push_back(4);itmp.push_back(5);itmp.push_back(7);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.391);ftmp.push_back(120.7);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CE1");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);itmp.push_back(8);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.393);ftmp.push_back(120.7);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CE2");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(7);itmp.push_back(9);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.393);ftmp.push_back(120.7);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CZ ");
  itmp.push_back(5);itmp.push_back(6);itmp.push_back(8);itmp.push_back(10);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.39);ftmp.push_back(120);ftmp.push_back(0);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['f']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Dpr
  ttmp.nchi=2;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(103.2);ftmp.push_back(120);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.495);ftmp.push_back(104.5);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD ");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.507);ftmp.push_back(105.5);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['p']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Dsn
  ttmp.nchi=1;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" OG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.417);ftmp.push_back(110.8);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['s']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Thr flipped CB and CG2
  ttmp.nchi=1;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.542);ftmp.push_back(111.5);ftmp.push_back(122);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" OG1");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.433);ftmp.push_back(109.5);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG2");
  itmp.push_back(5);itmp.push_back(1);itmp.push_back(4);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.521);ftmp.push_back(110.5);ftmp.push_back(120);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['t']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Dtr
  ttmp.nchi=2;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.5);ftmp.push_back(113.8);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD1");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.365);ftmp.push_back(126.9);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD2");
  itmp.push_back(6);itmp.push_back(4);itmp.push_back(5);itmp.push_back(7);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.433);ftmp.push_back(126.7);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" NE1");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);itmp.push_back(8);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.375);ftmp.push_back(110.2);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CE2");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(7);itmp.push_back(9);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.413);ftmp.push_back(107.2);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CE3");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(7);itmp.push_back(10);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.4);ftmp.push_back(133.9);ftmp.push_back(0);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CZ2");
  itmp.push_back(5);itmp.push_back(7);itmp.push_back(9);itmp.push_back(11);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.399);ftmp.push_back(122.4);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CZ3");
  itmp.push_back(5);itmp.push_back(7);itmp.push_back(10);itmp.push_back(12);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.392);ftmp.push_back(118.7);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CH2");
  itmp.push_back(7);itmp.push_back(9);itmp.push_back(11);itmp.push_back(13);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.372);ftmp.push_back(117.5);ftmp.push_back(0);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['w']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Dty
  ttmp.nchi=2;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.53);ftmp.push_back(110.5);ftmp.push_back(122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG ");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.511);ftmp.push_back(113.8);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD1");
  itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.394);ftmp.push_back(120.8);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CD2");
  itmp.push_back(6);itmp.push_back(4);itmp.push_back(5);itmp.push_back(7);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.394);ftmp.push_back(120.8);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CE1");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(6);itmp.push_back(8);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.392);ftmp.push_back(121.1);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CE2");
  itmp.push_back(4);itmp.push_back(5);itmp.push_back(7);itmp.push_back(9);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.392);ftmp.push_back(121.1);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CZ ");
  itmp.push_back(5);itmp.push_back(6);itmp.push_back(8);itmp.push_back(10);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.385);ftmp.push_back(119.5);ftmp.push_back(0);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" OH ");
  itmp.push_back(6);itmp.push_back(8);itmp.push_back(10);itmp.push_back(11);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.376);ftmp.push_back(119.7);ftmp.push_back(180);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['y']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
  //Dva
  ttmp.nchi=1;
  ttmp.atnames.push_back(" CB ");
  itmp.push_back(2);itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.546);ftmp.push_back(111.5);ftmp.push_back(122.5);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG1");
  itmp.push_back(0);itmp.push_back(1);itmp.push_back(4);itmp.push_back(5);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.521);ftmp.push_back(110.5);ftmp.push_back(181);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  ttmp.atnames.push_back(" CG2");
  itmp.push_back(5);itmp.push_back(1);itmp.push_back(4);itmp.push_back(6);
  ttmp.former3AtomIdx.push_back(itmp);itmp.clear();
  ftmp.push_back(1.521);ftmp.push_back(110.5);ftmp.push_back(122.6);
  ttmp.ic.push_back(ftmp);ftmp.clear();
  sidechainTopo['v']=ttmp;
  ttmp.atnames.clear();ttmp.former3AtomIdx.clear();ttmp.ic.clear();
}


RotamerBuilder::~RotamerBuilder()
{
  stru.clear();
  sc.clear();
  phi.clear();
  psi.clear();
  chi.clear();
  probRot.clear();
  maxProb.clear();
  nrots.clear();
  subStat.clear();
  sidechainTopo.clear();
}


void RotamerBuilder::LoadBBdepRotlib2010FromBuffer(const uint8_t *data, size_t len)
{
  if(data==NULL || len==0){
    throw std::runtime_error("rotamer library buffer is empty");
  }
  struct RotlibIndexTables {
    std::array<int, 256> chin;
    std::array<int, 256> rotn;
    std::array<int, 256> rotl;
  };
  static const RotlibIndexTables tables = []() {
    RotlibIndexTables t;
    t.chin.fill(-1);
    t.rotn.fill(0);
    t.rotl.fill(0);
    t.chin['R']=4;t.chin['N']=2;t.chin['D']=2;t.chin['C']=1;t.chin['Q']=3;t.chin['E']=3;t.chin['H']=2;t.chin['I']=2;
    t.chin['L']=2;t.chin['K']=4;t.chin['M']=3;t.chin['F']=2;t.chin['P']=2;t.chin['S']=1;t.chin['T']=1;t.chin['W']=2;
    t.chin['Y']=2;t.chin['V']=1;
    t.chin['r']=4;t.chin['n']=2;t.chin['d']=2;t.chin['c']=1;t.chin['q']=3;t.chin['e']=3;t.chin['h']=2;t.chin['i']=2;
    t.chin['l']=2;t.chin['k']=4;t.chin['m']=3;t.chin['f']=2;t.chin['p']=2;t.chin['s']=1;t.chin['t']=1;t.chin['w']=2;
    t.chin['y']=2;t.chin['v']=1;

    t.rotn['R']=75;t.rotn['N']=36;t.rotn['D']=18;t.rotn['C']=3;t.rotn['Q']=108;t.rotn['E']=54;t.rotn['H']=36;
    t.rotn['I']=9;t.rotn['L']=9;t.rotn['K']=73;t.rotn['M']=27;t.rotn['F']=18;t.rotn['P']=2;t.rotn['S']=3;
    t.rotn['T']=3;t.rotn['W']=36;t.rotn['Y']=18;t.rotn['V']=3;
    t.rotn['r']=75;t.rotn['n']=36;t.rotn['d']=18;t.rotn['c']=3;t.rotn['q']=108;t.rotn['e']=54;t.rotn['h']=36;
    t.rotn['i']=9;t.rotn['l']=9;t.rotn['k']=73;t.rotn['m']=27;t.rotn['f']=18;t.rotn['p']=2;t.rotn['s']=3;
    t.rotn['t']=3;t.rotn['w']=36;t.rotn['y']=18;t.rotn['v']=3;

    t.rotl['R']=0;t.rotl['N']=75;t.rotl['D']=111;t.rotl['C']=129;t.rotl['Q']=132;t.rotl['E']=240;t.rotl['H']=294;
    t.rotl['I']=330;t.rotl['L']=339;t.rotl['K']=348;t.rotl['M']=421;t.rotl['F']=448;t.rotl['P']=466;t.rotl['S']=468;
    t.rotl['T']=471;t.rotl['W']=474;t.rotl['Y']=510;t.rotl['V']=528;
    t.rotl['r']=531;t.rotl['n']=606;t.rotl['d']=642;t.rotl['c']=660;t.rotl['q']=663;t.rotl['e']=771;t.rotl['h']=825;
    t.rotl['i']=861;t.rotl['l']=870;t.rotl['k']=879;t.rotl['m']=952;t.rotl['f']=979;t.rotl['p']=997;t.rotl['s']=999;
    t.rotl['t']=1002;t.rotl['w']=1005;t.rotl['y']=1041;t.rotl['v']=1059;
    return t;
  }();

  FV1 ftmp,stmp;
  FV2 ctmp;
  chi.reserve(nres);
  nrots.reserve(nres);
  probRot.reserve(nres);
  maxProb.reserve(nres);
  for(int i=0;i<nres;i++){
    float mp=0.;
    unsigned char aa = static_cast<unsigned char>(seq[i]);
    if(subStat[i]==0||seq[i]=='A'||seq[i]=='G'||seq[i]=='a'){
      goto CT_BUF;
    }
    if(tables.chin[aa]<0){
      throw std::runtime_error("unsupported amino acid character in rotlib lookup");
    }
    {
      float phi_val=IsFiniteF32(phi[i]) ? phi[i] : -60.0f;
      float psi_val=IsFiniteF32(psi[i]) ? psi[i] : 60.0f;
      float p=phi_val+180.;
      int phin=((int)floor((p+5.)/10.) % 36 + 36) % 36;
      p=psi_val+180.;
      int psin=((int)floor((p+5.)/10.) % 36 + 36) % 36;

      int Xn=tables.chin[aa];
      int nrot_max=tables.rotn[aa];
      size_t rec_offset=(1296ULL*(size_t)tables.rotl[aa]+(36ULL*(size_t)phin+(size_t)psin)*(size_t)nrot_max)*20ULL;
      float ap=0.;
      for(int j=0;j<nrot_max;j++){
        if(rec_offset+20ULL>len){
          throw std::runtime_error("rotamer library buffer truncated");
        }
        memcpy(&p,data+rec_offset,4);
        if(p<ROT_PROB_CUT_MIN)break;
        if(p==0.) p=1e-7;
        if(p>mp) mp=p;
        stmp.push_back(p);
        for(int k=0;k<Xn;k++){
          short sht=0;
          memcpy(&sht,data+rec_offset+4ULL+2ULL*(size_t)k,2);
          ftmp.push_back(((float)sht)/10.);
        }
        rec_offset+=20ULL;
        ctmp.push_back(ftmp);
        ftmp.clear();
        ap+=p;
        if(ap>ROT_PROB_CUT_ACC)break;
      }
    }
CT_BUF:
    chi.push_back(ctmp);
    ctmp.clear();
    nrots.push_back(stmp.size());
    probRot.push_back(stmp);
    stmp.clear();
    maxProb.push_back(mp);
  }
}

namespace {
const std::array<Topology, 256>& StaticSidechainTopoTable() {
  static const std::array<Topology, 256> table = []() {
    RotamerBuilder tmp;
    tmp.AssignSidechainTopology();
    std::array<Topology, 256> arr{};
    for (auto& kv : tmp.sidechainTopo) {
      arr[static_cast<unsigned char>(kv.first)] = std::move(kv.second);
    }
    return arr;
  }();
  return table;
}
}  // namespace

void RotamerBuilder::BuildSidechainFromBuffer(const uint8_t *data, size_t len)
{
  static const std::array<float, 256> kWRotlib = []() {
    std::array<float, 256> w{};
    w['C']=WGT_CYS; w['D']=WGT_ASP; w['E']=WGT_GLU; w['F']=WGT_PHE; w['H']=WGT_HIS; w['I']=WGT_ILE;
    w['K']=WGT_LYS; w['L']=WGT_LEU; w['M']=WGT_MET; w['N']=WGT_ASN; w['P']=WGT_PRO; w['Q']=WGT_GLN;
    w['R']=WGT_ARG; w['S']=WGT_SER; w['T']=WGT_THR; w['V']=WGT_VAL; w['W']=WGT_TRP; w['Y']=WGT_TYR;
    w['c']=WGT_DCY; w['d']=WGT_DAS; w['e']=WGT_DGL; w['f']=WGT_DPN; w['h']=WGT_DHI; w['i']=WGT_DIL;
    w['k']=WGT_DLY; w['l']=WGT_DLE; w['m']=WGT_MED; w['n']=WGT_DAS; w['p']=WGT_DPR; w['q']=WGT_DGN;
    w['r']=WGT_DAR; w['s']=WGT_DSN; w['t']=WGT_DTH; w['v']=WGT_DVA; w['w']=WGT_DTR; w['y']=WGT_DTY;
    return w;
  }();
  // Populate wRotlib using fast char->float array assignment? No, SelfEnergy uses wRotlib[seq[site]]:
  // keep LoadParameter only outside or fill quickly via pre-built array? Wait - LoadParameter is only 36 entries,
  // or keep wRotlib unused? Wait: SelfEnergy::RotamerPreferenceEnergy reads this->wRotlib[seq[site]]!
  for (int i = 0; i < nres; ++i) {
    unsigned char aa = static_cast<unsigned char>(seq[i]);
    if (kWRotlib[aa] != 0.0f) {
      wRotlib[seq[i]] = kWRotlib[aa];
    }
  }
  LoadBBdepRotlib2010FromBuffer(data, len);
  const auto& topo_table = StaticSidechainTopoTable();

  FV1 p_tmp(3), xyz_tmp(3);
  for(int i=0;i<nres;i++){
    if(subStat[i]==0)stru[i]=pdb[i];
    else if(seq[i]=='G')continue;
    else{
      const Topology& topo = topo_table[static_cast<unsigned char>(seq[i])];
      for(size_t a=0;a<topo.atnames.size();a++){
        stru[i].atNames.push_back(topo.atnames[a]);
        stru[i].atTypes.push_back(topo.atnames[a][1]);
      }
      p_tmp = topo.ic[0];
      Internal2Cartesian(stru[i].xyz[2],stru[i].xyz[0],stru[i].xyz[1],p_tmp,xyz_tmp);
      stru[i].xyz.push_back(xyz_tmp);
    }
  }

  sc.resize(nres);
  FV2 rxyz, ftmp2;
  for(int i=0;i<nres;i++){
    if(nrots[i]!=0){
      const Topology& topo = topo_table[static_cast<unsigned char>(seq[i])];
      sc[i].resize(nrots[i]);
      for(int j=0;j<nrots[i];j++){
        rxyz.clear();
        rxyz.reserve(topo.atnames.size());
        ftmp2 = stru[i].xyz;
        const FV1& dihe = chi[i][j];
        int chipos = 0;
        for(size_t a=1;a<topo.atnames.size();a++){
          const IV1& inx = topo.former3AtomIdx[a];
          p_tmp = topo.ic[a];
          if(p_tmp[2]==181.0f){
            p_tmp[2]=dihe[chipos++];
          }
          Internal2Cartesian(ftmp2[inx[0]],ftmp2[inx[1]],ftmp2[inx[2]],p_tmp,xyz_tmp);
          ftmp2.push_back(xyz_tmp);
          rxyz.push_back(xyz_tmp);
        }
        sc[i][j] = std::move(rxyz);
      }
    }
  }
  subStat.clear();
}

void RotamerBuilder::BuildSidechain()
{
  LoadParameter();
  LoadBBdepRotlib2010();
  AssignSidechainTopology();
  int i,j;
  for(i=0;i<nres;i++){
    LoadBackbone(i);
  }

  FV2 rxyz;
  FV3 rtmp;
  for(i=0;i<nres;i++){
    if(nrots[i]!=0){
      for(j=0;j<nrots[i];j++){
        SideChain(i,j,rxyz);
        rtmp.push_back(rxyz);
      }
    }
    sc.push_back(rtmp);
    rtmp.clear();
  }  
  sidechainTopo.clear();
  subStat.clear();
}

