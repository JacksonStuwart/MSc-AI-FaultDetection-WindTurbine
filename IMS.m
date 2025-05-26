%% Introduction
% This program visualize the vibration results of run-to-failure tests of REBs conducted by IMS
% The plot of Time Domain Features (TDFs) includes RMS, Peak,Kurtosis,crestfactor are presented
% The time wave and spectrum is presented for any requested point. 

%% Start 
clc; clear all; close all

%% Initial Parameters
Fs=20000; 
N=20480;
t=linspace(0,N/Fs,N);
ShaftSpeed=2000/60;
ShaftSpeed=1959.2/60;

BPFI=8.908*ShaftSpeed ; BPFO=7.092*ShaftSpeed ; BSF=4.197*ShaftSpeed ;


%% Load data
load('IMS second test\2nd_test-4sensor.mat')

VibData=S1;    % Select sensor to see the resutls: S1,S2,S3,S4

Life=VibData(1,:);
Acc=VibData(2:end,:);

%% TDF Calculation and presentation
%RMS
RMS=rms(Acc);
figure(1); subplot(3,2,1); plot(RMS); grid on; hold on
xlabel('Signal Number'); ylabel('RMS & Peak (g)')

%Peak
Peak=max(abs(Acc));
subplot(3,2,1); plot(Peak); grid on; hold on
legend('RMS','Peak','location','northwest')

%Kurtosis
K=kurtosis(Acc);
subplot(3,2,3); plot(K); grid on; hold on
xlabel('Signal Number'); ylabel('Kurtosis')

%Crest Factor
CF=Peak./RMS;
figure(1); subplot(3,2,5); plot(CF); grid on; hold on
xlabel('Signal Number'); ylabel('CF')

%% Time wave and Spectrum presentation
SignalNumber=1;
i = 0;
while SignalNumber<=3000
   
    x=input('Enter SignalNumber : ');
    
    if strcmp(x,'Finish'); break; end
    
    i = i+1;
    a = floor(i/4); c = abs(2.1-a);
    b = i - a*4;
    
    figure(1); subplot(3,2,1); plot(x,Peak(x),'*','color',[1-b/4 b/4 1-b/4],'linewidth',2);
    figure(1); subplot(3,2,3); plot(x,K(x)  ,'*','color',[1-b/4 b/4 1-b/4],'linewidth',2);
    figure(1); subplot(3,2,5); plot(x,CF(x) ,'*','color',[1-b/4 b/4 1-b/4],'linewidth',2);
    
     
    Signal=Acc(:,x);
    figure(1); subplot(3,2,2); plot(t,Signal,'color',[1-b/4 b/4 1-b/4]); hold on
    grid on
    xlabel('t (s)')
    ylabel('Amplitude (g)')
    
    [Y,f]=spect_gen(Signal,Fs);
    subplot(3,2,4); plot(f,Y,'color',[1-b/4 b/4 1-b/4]);  hold on
    title ('FFT of Vibration signal')
    xlabel 'Frequency (Hz)'
    ylabel 'Amplitude (g)'
    xlim([0 1000])
    
    subplot(3,2,6); plot(f,Y,'color',[1-b/4 b/4 1-b/4]);  hold on
    title ('FFT of Vibration signal')
    xlabel 'Frequency (Hz)'
    ylabel 'Amplitude (g)'
    grid on
    xlim([0 Fs/2.5])
    
    
    %Plot the characteristic frequencies
    subplot(3,2,4); xline(BPFI,'--y','BPFI');
    subplot(3,2,4); xline(2*BPFI,'--y','2xBPFI');
    subplot(3,2,4); xline(3*BPFI,'--y','3xBPFI');
    
    subplot(3,2,4); xline(BSF,'--g','BSF');
    subplot(3,2,4); xline(2*BSF,'--g','2xBSF');
    subplot(3,2,4); xline(3*BSF,'--g','3xBSF');
    
    subplot(3,2,4); xline(BPFO,'--r','BPFO');
    subplot(3,2,4); xline(2*BPFO,'--r','2xBPFO');
    subplot(3,2,4); xline(3*BPFO,'--r','3xBPFO'); 
end
