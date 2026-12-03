function T = aaSignificant(model, nSigma)

    arguments
        model
        nSigma = 1
    end

    [A,B,C,D,F,dA,dB,dC,dD,dF] = polydata(model);

    polys = {A,B,C,D,F};
    stds  = {dA,dB,dC,dD,dF};
    names = {'A','B','C','D','F'};

    Parameter = strings(0,1);
    Estimate = zeros(0,1);
    StdDev = zeros(0,1);

    for i = 1:length(names)

        if isempty(polys{i})
            continue
        end

        if numel(polys{i}) == 1 && ~strcmp(names{i}, 'B')
            continue
        end

        free = model.Structure.(names{i}).Free;

        for j = find(free(:))'

            Parameter(end+1,1) = sprintf('%s%d', ...
                lower(names{i}), j-1);

            Estimate(end+1,1) = polys{i}(j);
            StdDev(end+1,1) = stds{i}(j);

        end
    end

    % Confidence intervals
    LowerCI = Estimate - nSigma*StdDev;
    UpperCI = Estimate + nSigma*StdDev;

    % Significance test
    Z = abs(Estimate)./StdDev;
    PValue = erfc(Z/sqrt(2));
    Significant = abs(Estimate) > nSigma*StdDev;

    % Generate table
    T = table(Parameter, Estimate, StdDev, ...
        LowerCI, UpperCI, Z, PValue, Significant);

    fprintf('Significance threshold: %.2f standard deviations\n', ...
        nSigma);

    fprintf('Significant parameters: %d/%d (%.1f%%)\n', ...
        sum(Significant), length(Significant), ...
        100*mean(Significant));

end