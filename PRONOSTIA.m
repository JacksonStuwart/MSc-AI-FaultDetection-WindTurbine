%% In the name of God
%  Vibration Signal Processing Course
%  Date: 1400.11.17

%% Time-domain Feature Study
clc; clear all; close all

%% Trend Study
% Plot the trend of time-domain features (TDF) for Pronostia 1-1 test (from acceleration signals and velocity signals
% TDFs includes RMS, Peak,Kurtosis,crestfactor

Fs=25600;
N=2560;
t=linspace(0,0.1,N);

%%Data:Ax 1_1,Ax 1_2,Ax 1_3,Ax 1_4,Ax 1_5,Ax 1_6,Ax 1_7,Ax 2_1,
%Ax 2_2,Ax 2_3,Ax 2_4,Ax 2_5,Ax 2_6,Ax 2_7,Ax 3_1,Ax 3_2,Ax 3_3;

load('Ax 1_1.mat')
life=ACCx(1,:);
Acc=ACCx(2:end,:);
%%RMS
RMS=rms(Acc);
figure(1); subplot(3,2,1); plot(RMS); grid on; hold on
xlabel('Signal Number'); ylabel('RMS_a_c_c(g)')
title ('RMS and Peak of  the Vibration signal')

%%Peak
Peak=max(abs(Acc));
subplot(3,2,1); plot(Peak); grid on; hold on
xlabel('Signal Number'); ylabel('Peak_a_c_c(g)')
%title ('Peak of  the Vibration signal')

%%STD
%STD=std(Acc);
%subplot(3,2,3); plot(STD); grid on; hold on
%xlabel('Signal Number'); ylabel('STD_a_c_c (g)')
%title ('STD of  the Vibration signal')

%Skewness
%Skewness=skewness(Acc);
%subplot(3,2,4); plot(Skewness); grid on; hold on
%xlabel('Signal Number'); ylabel('Skewness_a_c_c (g)')
%title ('Skewness of  the Vibration signal')

%Kurtosis
Kurtosis=kurtosis(Acc);
subplot(3,2,3); plot(Kurtosis); grid on; hold on
xlabel('Signal Number'); ylabel('Kurtosis_a_c_c (g)')
title ('Kurtosis of  the Vibration signal')

%crestfactor
crestfactor=Peak./RMS;
figure(1); subplot(3,2,5); plot(crestfactor); grid on; hold on
xlabel('Signal Number'); ylabel('Kerasfactor_a_c_c(g)')
title ('crestfactor of  the Vibration signal')

SignalNumber=1;
i = 0;
while SignalNumber<=3000
    
    x=input('Enter SignalNumber : ')
    if strcmp(x,'Finish'); break; end
    
    i = i+1;
    a = floor(i/4); c=a+0.5; %c = abs(2.1-a);
    b = i - a*4;
    
    figure(1); subplot(3,2,1); plot(x,RMS(x),'*','color',[1-b/4 b/4 1-b/4]);
    %figure(1); subplot(3,2,2); plot(x,Peak(x),'*','color',[1-b/4 b/4 1-b/4]);
    figure(1); subplot(3,2,2); plot(x,Kurtosis(x),'*','color',[1-b/4 b/4 1-b/4]);
    figure(1); subplot(3,2,3); plot(x,crestfactor(x),'*','color',[1-b/4 b/4 1-b/4]);
    %figure(1); subplot(3,2,5); plot(x,Kurtosis(x),'*','color',[1-b/4 b/4 1-b/4]);
    
    Signal=Acc(:,(x));
    figure(1); subplot(3,2,2); plot(t,Signal,'color',[1-b/4 b/4 1-b/4],'LineWidth',c*0.9); hold on
    title('Time signal RMS of vibration signals')
    grid on
    xlabel('Time')
    ylabel('Amplitude (g)')
    
    [Y,f]=spect_gen(Signal,Fs);
    subplot(3,2,4); plot(f,Y,'color',[1-b/4 b/4 1-b/4],'LineWidth',c*0.9);  hold on
    title ('FFT of Vibration signal')
    xlabel 'Frequency (Hz)'
    ylabel 'Amplitude (g)'
    grid on
    xlim([0 1000])
    
    subplot(3,2,6); plot(f,Y,'color',[1-b/4 b/4 1-b/4],'LineWidth',c*0.9);  hold on
    title ('FFT of Vibration signal')
    xlabel 'Frequency (Hz)'
    ylabel 'Amplitude (g)'
    grid on
    xlim([0 10000])
    %Plot the characteristic frequencies
    yy = min(Y):1e-4:max(Y);
    subplot(3,2,4); plot(221.6*ones(1,length(yy)),yy,'--','LineWidth',2);
    subplot(3,2,4); plot(168.3*ones(1,length(yy)),yy,'--','LineWidth',2);
    subplot(3,2,4); plot(107.7*ones(1,length(yy)),yy,'--','LineWidth',2); %legend('FFT','BPFI','BPFO','BFS'); %hold on
    subplot(3,2,4); plot(2*221.6*ones(1,length(yy)),yy,'--','LineWidth',2);
    subplot(3,2,4); plot(2*168.3*ones(1,length(yy)),yy,'--','LineWidth',2);
    subplot(3,2,4); plot(2*107.7*ones(1,length(yy)),yy,'--','LineWidth',2);
    subplot(3,2,4); plot(3*221.6*ones(1,length(yy)),yy,'--','LineWidth',2);
    subplot(3,2,4); plot(3*168.3*ones(1,length(yy)),yy,'--','LineWidth',2);
    subplot(3,2,4); plot(3*107.7*ones(1,length(yy)),yy,'--','LineWidth',2);
    
    
end


