%% Data
clear; close all; clc;
S = load('Project/projectData26.mat','waterflowData');
y = S.waterflowData(:);
assert(all(isfinite(y) & y>0));
t = (1:numel(y))';
dates = datetime(1988,1,1)+caldays(t-1);
H = [1 15 30];
trainEnd = find(dates<datetime(1992,10,1),1,'last');
assert(trainEnd==1735 && dates(end)>=datetime(1993,5,31));
V = {find(dates>=datetime(1992,10,1) & dates<=datetime(1992,11,30));
     find(dates>=datetime(1993,4,1) & dates<=datetime(1993,5,31))};

%% Transformation, GLS seasonality and sparse ARMA
z = 2*(sqrt(y)-1);
X = [ones(size(t)), sin(2*pi*t/365), cos(2*pi*t/365)];
train = (trainEnd-1094:trainEnd)';
[mdl,beta,A,C,x,s] = fitPartA(z,X,train);
present(mdl); disp(beta);
figure; plot(dates,[z,s]); grid on;
legend('Transformed flow','Seasonality');

%% Residual analysis
innov = filter(A,C,x(train));
[pm,pl] = checkWhite(innov(51:end),7,true);
fprintf('Training: Monti p=%.5g, Ljung-Box p=%.5g\n',pm,pl);
e = filter(A,C,x);
for f = 1:2
    [pm,pl] = checkWhite(e(V{f}),0,false);
    fprintf('Validation %d: Monti p=%.5g, Ljung-Box p=%.5g\n',f,pm,pl);
end

%% Prediction and modelling window sensitivity
windows = [1095 1460 1735]; % Use 1095 alone for a quick run.
[P,E,B] = predictPartA(y,x,s,A,C,H);
T = [];
for days = windows
    if days==1095
        pp=P; ee=E; bb=B;
    else
        [~,~,a,c,xx,ss] = fitPartA(z,X,(trainEnd-days+1:trainEnd)');
        [pp,ee,bb] = predictPartA(y,xx,ss,a,c,H);
    end
    for f = 1:2
        if days==1095, figure; tiledlayout(3,1); end
        for j = 1:3
            h=H(j); ii=V{f}; ii=ii(ii-h>=trainEnd);
            err=y(ii)-pp(ii,j); en=y(ii)-bb(ii,j); ec=y(ii)-ee(ii,j);
            den=mean(en.^2);
            T(end+1,:)=[days,f,h,numel(ii),sqrt(mean(err.^2)),sqrt(den), ...
                mean(err.^2)/den,mean(ec.^2)/den,mean(err),var(err,1)];
            if days==1095
                nexttile; plot(dates(ii),[y(ii),pp(ii,j),ee(ii,j),bb(ii,j)]); grid on;
                title(sprintf('Validation %d, k=%d',f,h));
                legend('Measured','ARMA','Combined','Naive','Location','best');
            end
        end
    end
end
validation = array2table(T,'VariableNames',{'Days','Period','Horizon','Samples', ...
    'ARMARMSE','NaiveRMSE','ARMARelMSE','CombinedRelMSE','Bias','ErrorVariance'});
disp(validation);
disp(varfun(@mean,validation,'InputVariables',{'ARMARelMSE','CombinedRelMSE'}, ...
    'GroupingVariables',{'Days','Horizon'}));

%% Reproduction check
Aref = [1 -1.0192283936122852 zeros(1,10) 0.037904823630458918];
Cref = [1 0 -0.0839219606645384 zeros(1,9) -0.02525696785987044];
bref = [6.7458679076884236;2.5771122595718481;3.0603863366973472];
coeffDiff = max(abs([A-Aref,C-Cref,(beta-bref)']));
fprintf('Max coefficient difference: %.3g\n',coeffDiff);
if coeffDiff>1e-6, warning('Refit differs from archived model; keep existing server coefficients.'); end
for j = 1:3
    h=H(j); o=trainEnd;
    ep=filter(A,C,x(1:o)); xp=filter(C,A,[ep;zeros(h,1)]);
    assert(abs(P(o+h,j)-max(1+0.5*(xp(end)+s(o+h)),0)^2)<1e-7);
end

%% Local functions
function [mdl,beta,A,C,x,s] = fitPartA(z,X,ii)
    beta = X(ii,:)\z(ii);
    for k = 1:2
        mdl = sparsePEM(z(ii)-X(ii,:)*beta);
        zw = filter(mdl.a,mdl.c,z(ii)); Xw = filter(mdl.a,mdl.c,X(ii,:));
        keep = (min(100,floor(numel(ii)/5))+1):numel(ii);
        beta = Xw(keep,:)\zw(keep);
    end
    s = X*beta; x = z-s; mdl = sparsePEM(x(ii));
    A = mdl.a(:)'; C = mdl.c(:)';
    assert(max(abs(roots(A)))<1 && max(abs(roots(C)))<1);
end

function mdl = sparsePEM(x)
    rho = sum(x(2:end).*x(1:end-1))/max(sum(x(1:end-1).^2),eps);
    A = [1 -max(-0.95,min(0.95,rho)) zeros(1,10) 0.001];
    C = [1 0 0.001 zeros(1,9) 0.001];
    m = idpoly(A,[],C,[],[],1,1);
    fa = false(1,13); fc = fa; fa([2 13]) = true; fc([3 13]) = true;
    m.Structure.A.Free = fa; m.Structure.C.Free = fc;
    mdl = pem(iddata(x,[],1),m,polyestOptions('InitialCondition','zero','Display','off'));
end

function [P,E,B] = predictPartA(y,x,s,A,C,H)
    P = nan(numel(y),numel(H)); E = P; B = P;
    for j = 1:numel(H)
        h = H(j); F = filter(C,A,[1 zeros(1,h-1)]); AF = conv(A,F);
        G = zeros(1,max([numel(C),numel(AF),h+1]));
        G(1:numel(C)) = C; G(1:numel(AF)) = G(1:numel(AF))-AF;
        q = filter(G(h+1:end),C,x); ii = (h+1:numel(y))';
        P(ii,j) = max(1+0.5*(q(1:end-h)+s(ii)),0).^2;
        B(ii,j) = y(ii-h);
        if h==1, E(ii,j)=P(ii,j); else, E(ii,j)=0.5*(P(ii,j)+B(ii,j)); end
    end
end

function [pm,pl] = checkWhite(e,npar,showPlot)
    e = e(:)-mean(e); n = numel(e); L = min(60,n-2);
    ac = zeros(L,1); pc = ac;
    for k = 1:L
        ac(k) = sum(e(1:n-k).*e(k+1:n))/sum(e.^2);
        a = toeplitz([1;ac(1:k-1)])\ac(1:k); pc(k) = a(end);
    end
    m = min(20,L); w = n*(n+2)./(n-(1:m)');
    pm = gammainc(sum(w.*pc(1:m).^2)/2,(m-npar)/2,'upper');
    pl = gammainc(sum(w.*ac(1:m).^2)/2,(m-npar)/2,'upper');
    if showPlot
        figure; tiledlayout(2,1); bound = 1.96/sqrt(n);
        nexttile; stem(1:L,ac); yline(bound,'r--'); yline(-bound,'r--'); title('Residual ACF');
        nexttile; stem(1:L,pc); yline(bound,'r--'); yline(-bound,'r--'); title('Residual PACF');
    end
end
