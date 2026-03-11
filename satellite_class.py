from pathlib import Path 
import sys
sys.path.append(str(Path(__file__).resolve().parent))
from dataclasses import dataclass
import numpy as np
from scipy.fftpack import fft,ifft,fftn,ifftn
import matplotlib.pyplot as plt
import parameters as pm
import logging
from fractions import Fraction
from scipy import signal
from scipy.interpolate import interp1d
#import pygad
import copy 
import myExceptions as exception
from AF.basic_functions import read_sc16q11 
from AF.beamSythesis import AF

@dataclass
class satellite_gps():
    def __init__(self,sv: int , fSample: int, message: list = None, bitRate: int = 50, chipRate: int = 1023000) -> None:
        if message:
            self.message = message
        self.sv = sv
        self.fSample = fSample
        self.bitRate = bitRate
        self.chipRate = chipRate
        self.message = message
        self.PRNGen()
        # tracking paramteres
        self.codeDelay = 0
        self.codeFreq = chipRate
        #
        self.carrFreq = 0

        self.remCarrPhase = 0
        # temp 
        #self.remCarrPhase1 = 0
        #
        self.remCodePhase = 0
        self.carrNCO = 0
        self.carrError = 0
        self.codeNCO = 0
        self.codeError = 0

        # tracking history
        self.codeNCOlog = []
        self.carrNCOlog = []
        self.Ip = []
        self.Qp = []
        self.carrPhase = []
        self.codePhase = []
        self.carrErrorlog = []
        #self.absSamples = []
       

       

    def shift(self,register, feedback, output):
        """
        """
        
        out = [register[i-1] for i in output]
        if len(out) > 1:
            out = sum(out) % 2
        else:
            out = out[0]
            
        fb = sum([register[i-1] for i in feedback]) % 2
        
        for i in reversed(range(len(register[1:]))):
            register[i+1] = register[i]
            
        register[0] = fb
        
        return out

    def PRNGen(self):
        """
        """
        SV = pm.SV
        # registers
        G1 = [1 for i in range(10)]
        G2 = [1 for i in range(10)]

        ca = [] 
        
        # create sequence
        for i in range(1023):
            g1 = self.shift(G1, [3,10], [10])
            g2 = self.shift(G2, [2,3,6,8,9,10], SV[self.sv]) 
            ca.append((g1 + g2) % 2)

        
        self.PRN = [2*el-1 for el in ca]

    
    
    def prnSignal (self, initPhase, phaseStep, blockSize) -> None:
        """
        genrate a ca code
        """
        #prnExt = np.append(np.insert(self.PRN,0,self.PRN[-1]),self.PRN[0])
        t = np.arange(0,blockSize)*phaseStep+initPhase
        t1 = np.floor((t)%len(self.PRN))
        return [self.PRN[int(i)] for i in t1]

        
    def shift_frequency_delay(self, df, dt) -> np.array:
        """
        """
        if not self.signal:
            raise exception.sateliteError('first run satelite.signal to genrate a baseband signal')
        else:
            N = len(self.signal)
            # shift frequency
            outSignalDopp = np.multiply(np.array(self.signal), np.exp(1.0j*2*np.pi*df/self.fSample*np.arange(N)).astype('c8'))

            intPart = int(round(dt * self.fSample,4))
            decimalPart =  round(dt * self.fSample,4)-intPart
            outSignalDelay = np.roll(outSignalDopp,intPart)
            if (decimalPart>0.01):
                freq = np.linspace(0,self.fSample,N)
                outSignalDelay = ifft(np.multiply(fft(outSignalDelay), np.exp(-1.0j*2*np.pi*decimalPart*freq/self.fSample)).astype('c8'))
            return outSignalDelay
    def acquisition(self, fp, threshold = 2) -> None:
        """
        this is acq
        """
        # Acquisision parameters

        maxDopp = pm.maxDoppFreq
        maxDelay = pm.maxCodeDelay
        deltaF = pm.deltaF
        deltaT = pm.deltaT
        numOfChips = int(pm.acquisitionTime/1e-3)
        numOfchecks = 1
        notFix = 1
        iter = 0
        iterHistory = 1
        iHistory = 0 
        jHistory = 0

        blksize = numOfChips*np.ceil((1023-self.remCodePhase)*self.fSample / self.codeFreq)
        chunk = int(2 * blksize)
        signal = self.prnSignal(0,self.chipRate/self.fSample,blksize)
    # 
        dopp = np.arange(-maxDopp,maxDopp,deltaF)
        delay = np.arange(0,maxDelay,deltaT)
        p = len(dopp)
        #q = len(delay)
        N = len(signal)

        while (notFix and iter<pm.maxOfIteration):
            iter = iter + 1   
            sig = read_sc16q11(fp,int(blksize))[0,:] 
            
            # acquistion matrix of channel 1
            # initialize
            Sf = fft(sig)
            Sfc = Sf.conj()
            acq =  np.reshape(np.repeat(signal,p),(p,N),order='F').astype('c8')
            # construct doppler shifted samples
            phi0 = 0#np.pi/10
            doppMat = (np.exp(1j*phi0)*np.exp(1.0j*2*np.pi/self.fSample*np.reshape(dopp,(p,1))*np.reshape(np.arange(N),(1,N)))).astype('c8')
            
            acqDopp = acq*doppMat

            ## fft approach to find code delay and doppler shift
            acqDoppFFT = fftn(acqDopp,axes = 1)

            outFFT = acqDoppFFT*Sfc
            out = ifftn(outFFT,axes = 1)/N
            
            (i,j) = np.unravel_index(np.abs(out).argmax(), out.shape)

            noiseLevel = np.average(np.abs(np.delete(np.delete(out,i,0),j,1)))
            logging.info(f'acquistion for PRN : {self.sv} ...')
           
            if (np.abs(out[i,j])> (noiseLevel + threshold)):
                if (iter > iterHistory+2):
                    numOfchecks = 1
                iterHistory = iter
                
                if (np.abs(iHistory-i)<3 and np.abs(jHistory-j)<3):
                    numOfchecks = numOfchecks+1
                iHistory = i
                jHistory = j
                
                if  (numOfchecks==1): 
                    notFix = 0
                    logging.info(f'acquistion for PRN : {self.sv} fixed: Indicator = {np.abs(out[i,j])-noiseLevel}')
                    #self.acqOut = np.max(10*np.log10(np.abs(out)))-np.mean(10*np.log10(np.abs(out)))
                    self.dopp = dopp[i] # base dopper
                    self.carrFreq = dopp[i] # vary in tracking
                    self.codeDelay = (j*self.chipRate/self.fSample)%1023
                    #self.delaylog.append(-j/self.fSample)
                
            
       
        
    def loopfilter(self, B = 2, ts = 1e-3):
                # loop filter
        zeta = 0.707
        wn = B/0.53
        #ts = len(data)/self.fSample
        #C1 = (8*zeta*wn+2*wn**2*ts)/((wn*ts)**2+4*zeta*wn*ts+4)
        #C2 = 4*(wn)**2/((wn*ts)**2+4*zeta*wn*ts+4)
        C2 = 1.414*wn
        C1 = 0.5*ts*wn**2
        return [C1,C2]

    def tracking(self, data, integTime = 1e-3,  D = 0.5):
        # integTime is in ms
        if not self.dopp is not None:
            raise exception.sateliteError('first run satelite.acquisition to find coarse estimates')
        else:
            #sig = sig[0:len(self.signal)]
            pass

        blksize = len(data)
        

        C1carr,C2carr = self.loopfilter(10,integTime)
        C1code,C2code = self.loopfilter(1,integTime)
        
        '''
        blksize = np.ceil((1023-self.remCodePhase)*self.fSample / self.codeFreq)
        #blksize = 4000
        chunk = int(2 * blksize)
        data = np.zeros((len(fp)*2,int(blksize)),dtype=np.complex64)

        for i in range(len(fp)):
            read_data = read_sc16q11(fp[i],int(blksize))
            for j in range(2):
                data[i*2+j] = read_data[j]
        data = data[0:-1,:]
        '''
        # update phase of carrerier and codedelay
        #carrPhase1 = self.remCarrPhase1-2*np.pi*self.carrFreq/self.fSample*np.arange(blksize)
        #self.remCarrPhase1 = (carrPhase1[-1]+carrPhase1[2]-carrPhase1[1])%(2*np.pi)
        # update phase of carrerier and codedelay
        carrPhase = self.remCarrPhase-2*np.pi*self.carrFreq/self.fSample*np.arange(blksize)
        self.remCarrPhase = (carrPhase[-1]+carrPhase[2]-carrPhase[1])%(2*np.pi)
        
        try:
            #w_MVDR = MVDR(np.matrix(data*np.exp(1j*carrPhase)),w.T)
            wn = np.array([np.correlate(data[0,:],data[0,:]),np.correlate(data[0,:],data[1,:]),np.correlate(data[0,:],data[2,:]),np.correlate(data[0,:],data[3,:])])/np.correlate(data[0,:],data[0,:])
            #wnOrth= find_orthogonal_vector(wn.ravel())[np.newaxis]
            #w_MVDR = LCMV(np.matrix(data*np.exp(1j*carrPhase)),np.vstack((w,wn.conj().T)).T,np.array([1,0]).T).conj().T

        except:
            w_MVDR = None
        #w_MVDR = w

        inputSignal = np.ravel(data * np.exp(1j*carrPhase))
        
        
        
        caSignal = self.prnSignal(self.remCodePhase,self.codeFreq/self.fSample, blksize)
        caSignalL = self.prnSignal(self.remCodePhase+D,self.codeFreq/self.fSample, blksize)
        caSignalE = self.prnSignal(self.remCodePhase-D,self.codeFreq/self.fSample, blksize)
        codePhase = (np.arange(0,blksize+1)*self.codeFreq/self.fSample+self.remCodePhase)
        self.remCodePhase = codePhase[-1] - self.chipRate*integTime

        
        Pcorr = np.correlate(inputSignal,caSignal)/len(inputSignal)
        Ecorr = np.correlate(inputSignal,caSignalE)/len(inputSignal)
        Lcorr = np.correlate(inputSignal,caSignalL)/len(inputSignal)
        Ip = np.real(Pcorr)
        Qp = np.imag(Pcorr)
        Ie = np.real(Ecorr)
        Qe = np.imag(Ecorr)
        Il = np.real(Lcorr)
        Ql = np.imag(Lcorr)
    
        E = np.sqrt(Ie**2+Qe**2)
        L = np.sqrt(Il**2+Ql**2)
        P = np.sqrt(Ip**2+Qp**2)
        
        
        # find pll parametes 
        carrError = np.arctan(Qp/(Ip+np.sign(Ip)*1e-6))
        #carrError = np.arctan2(Qp,Ip)
        #carrError = carrError/3
        carrNCO= (C1carr+C2carr)*carrError+(C1carr-C2carr)*self.carrError+self.carrNCO#+Cp*(ferror+self.ferror)
        self.carrNCO = carrNCO
        #self.carrPhase = carrPhaseerror
        self.carrFreq = self.dopp + carrNCO
        self.carrError = carrError
        
        
        # set dll params
        codeError = (1-D/2)*(E-L)/(E+L)

        
        codeNCO = (C1code+C2code)*codeError + (C1code-C2code)*self.codeError + self.codeNCO
        self.codeNCO = codeNCO
        #self.carrPhase = carrPhaseerror
        self.codeFreq = self.chipRate - codeNCO
        self.codeError = codeError
        
        self.carrNCOlog.append(carrNCO)
        self.codeNCOlog.append(codeNCO)
        self.Ip.append(Ip)
        self.Qp.append(Qp)
        self.carrPhase.append(self.remCarrPhase)
        self.codePhase.append(self.remCodePhase)
        self.carrErrorlog.append(self.carrError)
        #self.absSamples.append([int(fpi.tell()/2) for fpi in fp])
    
    def CN0(self, N):
        
        CN0 = np.zeros(len(self.Ip)//N)
        for i in range(len(CN0)):
            s = np.vectorize(complex)(self.Ip[i*N:i*N+N],self.Qp[i*N:i*N+N])
            # first solution
            #Pd = np.average(np.abs(np.real(s)))**2
            #Pt = np.average(np.abs(s)**2)
            #Pn = Pt-Pd
            
            # second solution
            M2 = np.average(np.abs(s)**2)
            M4 = np.average(np.abs(s)**4)
            Pd = np.sqrt(np.abs(2*M2**2-M4))
            Pn = np.abs(M2-Pd)

            
            CN0[i] = 10*np.log10(Pd/Pn) + 30

        return CN0
    
    def findPreamble(self):
        preamble = [1,-1,-1,-1,1,-1,1,1]
        t = np.arange(0,int(8*20))/20
        t1 = np.floor((t)%8)
        preambleSignal =  [preamble[int(i)] for i in t1]
        ISignal = 2*(np.array(self.Ip)>0)-1
        corrSignal = signal.correlate(preambleSignal,ISignal)

        # find indexes where max hapens and add index 0 to the results. this helps in further steps when we use diff
        # as preambles have 6 seconds distance
        maxIndexes = np.where(np.abs(corrSignal)==np.max(np.abs(corrSignal)))[0]
        
        spanIndexes = np.cumsum(np.diff(np.insert(maxIndexes,0,0)))%6000
        # the most frequent value in spanINdexes matched with preamble
        preambleIndex = maxIndexes[np.where(spanIndexes==np.bincount(spanIndexes).argmax())[0][0]]

        return preambleIndex

        
        
        
        
        

if __name__ == '__main__' :
    logging.basicConfig(format='[%(levelname)s - %(asctime)s]\t<%(module)s::%(funcName)s>\t%(message)s',
                            level=logging.INFO)
    cdPath = Path(pm.inPath)
    C = np.load(Path(cdPath, 'C.npy'))
    synchFlag = False
    fSample = pm.fSample
    numberOfAntenna = 7
    threshold = 300
    numberOfRx = 8
    synchindex = []
    jumpbytes = int(8*pm.throwAwaySamples) # 2cahnnelsIQand2Bytes
    integrationTime = pm.integrationTime
    numOfChipsTracking = int(integrationTime/1e-3)
    acquisitionTime = pm.acquisitionTime
    chunk = 2*int(acquisitionTime*fSample)# acquistion itegration time
    
    stemp = np.load("xx.npy")
    stemp = stemp/stemp[0]
    stemp = stemp/np.linalg.norm(stemp)

    # Acquisision parameters
    maxDopp = pm.maxDoppFreq
    maxDelay = pm.maxCodeDelay
    deltaF = pm.deltaF
    deltaT = pm.deltaT
    # 
    dopp = np.arange(-maxDopp,maxDopp,deltaF)
    delay = np.arange(0,maxDelay,deltaT)
    
    ## hard acquisition
    hardAcq = pm.hardAcq
    satsInView = []
    if hardAcq:
        for sv in range(1,33):#[25,29,32,28,31,6]:
            with open(Path(cdPath, 'SDR1.bin'), 'rb') as fp:
                fp.seek(jumpbytes)
                sat = satellite_gps(sv,fSample)
                sat.acquisition(fp,pm.acqPowerIndicator)
                if (sat.carrFreq != 0):
                    satsInView.append(sv)

    
    af = AF()
    af.synthesis([np.pi/10,0],configuration ='cylindrical',elmentPatternFlag = False)
    #  channel 1 processing
    sat1 = satellite_gps(12, fSample)
    sat = []
    

    
    with open(Path(cdPath, 'SDR1.bin'), 'rb') as fp:
                    fp.seek(jumpbytes)
                    sat1.acquisition(fp,pm.acqPowerIndicator)
    #prnSig = sat1.prnSignal(-0.5,sat1.chipRate/sat1.fSample,100000)

    #N = len(sat1.signal)
    # acquistion matrix of channel 1
    
    
    #w = [np.ones((1,numberOfAntenna),dtype='c8')]
    steerVect = []
    for i in range(numberOfAntenna):
        steerVect.append([])

    # phase shoud be entered in range 0-2*pi
    # for prn24
    
    # Calibration
    

    if (pm.calibration == 1):
        for i in range(numberOfAntenna):
            sat.append(copy.deepcopy(sat1))

        with open(Path(cdPath, 'SDR1.bin'), 'rb') as fp1:
            with open(Path(cdPath, 'SDR2.bin'), 'rb') as fp2:
                with open(Path(cdPath, 'SDR3.bin'), 'rb') as fp3:
                    with open(Path(cdPath, 'SDR4.bin'), 'rb') as fp4:
                        fp1.seek(jumpbytes)
                        fp2.seek(jumpbytes)
                        fp3.seek(jumpbytes)
                        fp4.seek(jumpbytes)
                        # compensate code delay for all files
                        read_sc16q11(fp1,int((1023-sat1.codeDelay) * fSample/pm.chipRate+1))
                        read_sc16q11(fp2,int((1023-sat1.codeDelay) * fSample/pm.chipRate+1))
                        read_sc16q11(fp3,int((1023-sat1.codeDelay) * fSample/pm.chipRate+1))
                        read_sc16q11(fp4,int((1023-sat1.codeDelay) * fSample/pm.chipRate+1))
                        fp = [fp1,fp2,fp3,fp4]
                        iteration = 0
                        while (True):
                            blksize = np.ceil((1023-sat1.remCodePhase)*sat1.fSample / sat1.codeFreq) + (numOfChipsTracking-1)*np.ceil((1023)*sat1.fSample / sat1.codeFreq)
                            data = np.zeros((len(fp)*2,int(blksize)),dtype=np.complex64)
                            iteration = iteration+1

                            for i in range(len(fp)):
                                read_data = read_sc16q11(fp[i],int(blksize))
                                for j in range(2):
                                    try:
                                        data[i*2+j] = read_data[j]
                                    except:
                                        break


                            #dataCal = C @ data[0:numberOfAntenna,:]
                            dataCal = data[0:numberOfAntenna,:]
                            for i in range(numberOfAntenna):
                                sat[i].tracking(dataCal[i,:],integrationTime)

                            Rxx = np.cov(dataCal[0:numberOfAntenna,:])
                            eigenvalues,eigenvectors = np.linalg.eig(Rxx)
                            K = np.count_nonzero(eigenvalues>threshold)# the noise level for the current gain setting is 2000!

                            Rinv = np.linalg.inv(Rxx)
                            A = []
                            g = [] 
                            for kk in range(K):
                                tempVect = eigenvectors[:,kk]/eigenvectors[0,kk]
                                A.append(tempVect/np.linalg.norm(tempVect))
                                g.append(0)
                            
                            
                            #A.append(Rxx[0]/Rxx[0,0])
                            #g.append(0)
                            #wH = Rinv @ A @ np.linalg.inv(A.conj().T@Rinv@A)@g
                            # throw away the phse iformation beforetracink filter lock
                            sss = 10
                            
                            c_ph0 = sat[0].carrPhase[-1]
                            Ip0 = sat[0].Ip[-1]
                            for i in range(numberOfAntenna):
                                c_ph = sat[i].carrPhase[-1]
                                Ip = sat[i].Ip[-1]
                                phi = c_ph-c_ph0-(sum(Ip0)*sum(Ip)<0)*np.pi
                                s = np.array(sat[i].Ip[-sss:-1])+ 1j*np.array(sat[i].Qp[-sss:-1])
                                M2 = np.average(np.abs(s)**2)
                                M4 = np.average(np.abs(s)**4)
                                Pd = np.sqrt(np.abs(2*M2**2-M4))
                                Pn = np.abs(M2-Pd)
                                
                                steerVect[i].append(np.abs(Ip[0]/Ip[0])*np.exp(-1j*phi))
                            #if (len (steerVect[0])>sss):
                                #musicSpectrum = af.MUSIC(np.cov(np.array(steerVect)[:,-sss:-1]),1)
                                #spectrum = af.steerMat @ np.array(steerVect)[:,-1]
                            if (iteration<39):
                                satSteer = np.array([1]+[0]*(numberOfAntenna-1))
                            else:
                                satSteer = np.array([value[-1] for index,value in enumerate(steerVect)])

                            if (K>0):
                                pass
                                #satSteer = satSteer*np.abs(eigenvectors[:,0])
                                
                            #A.append(satSteer)
                            A.append(stemp)
                            g.append(1)
                            A = np.array(A).T

                            #w = Rinv @ A @ np.linalg.inv(A.conjugate().T@Rinv@A)@np.array(g)
                            


                            ###########
                            #U_perp = eigenvectors[:, :K]  # remove interference direction
                            # Project s onto the nullspace
                            #w = (np.eye(numberOfAntenna)-U_perp @ U_perp.conj().T) @ satSteer
                            #w = (np.eye(numberOfAntenna)-U_perp @ U_perp.conj().T) @ np.array([0,0,0,0,0,0,1])
                            #########

                            #######
                            spec, w = af.MVDR(dataCal,stemp)
                            #spec, w = af.LCMV(dataCal,A,g)                           
                        
                            w /= np.linalg.norm(w)

                            y = w.conj()@dataCal
                            sat1.tracking(y,integrationTime)
                            aaa = 1



                        

        
